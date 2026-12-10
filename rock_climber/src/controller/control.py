"""Choose the next move, advance its phase, then issue one tick of motor and grip commands."""
import math
from dataclasses import replace

from src.body.limbs import is_hand, limb_specs
from src.controller import jump
from src.controller.interface import Command, ControllerState, Phase, World
from src.controller.motion import glide_seconds, joint_rates
from src.controller.planner import PlannerView, candidates, held_points, keeps_enough_support, prepare_pose

BLOCK_SECONDS = 3.0
RETURN_BLOCK_SECONDS = 2.0  # stops a limb dithering straight back to the hold it just left
RECOVER_SECONDS = 1.5
REPOSITION_SETTLE_SECONDS = 0.2


def make_world(config, route):
    """The fixed facts the controller needs about its body and the wall."""
    body = config["body_proportions"]
    limb_parts = ("upper_arm", "forearm", "thigh", "shin")
    mass = body["torso"]["mass_kg"] + 2 * sum(body[part]["mass_kg"] for part in limb_parts)
    return World(
        route=route, specs=limb_specs(body, config["joint_limits_rad"]),
        foot_radius_m=body["foot_radius_m"], weight=mass * -config["physics"]["gravity_m_per_s2"],
        leg_length=body["thigh"]["length_m"] + body["shin"]["length_m"],
        max_rate=config["motors"]["max_speed_rad_per_s"],
    )


def start(observation):
    """The controller state at the start of a climb."""
    return ControllerState(Phase.STABILISE, observation.t, observation.torso, observation.torso,
                           tuple(observation.joint_angles), blocked={}, visits={}, move_log=[])


def control(style, world, state, observation, progress):
    """One tick: the new controller state and the Command for the body."""
    state = replace(state, checkpoint=_checkpoint(world.route.checkpoints, state.checkpoint, observation.torso))
    command = Command()
    if _lost_support_after_catch(state, observation, progress):
        state = _abandon_move(state, observation, command)
    else:
        state = _advance(style, world, state, observation, progress, command)
    targets, rates = joint_rates(style, world, state, observation)
    command.joint_rates = rates
    if state.phase is Phase.PREPARE:
        command.slack.append(state.move.limb)
    return replace(state, joint_targets=tuple(targets)), command


def _checkpoint(checkpoints, index, torso):
    while index < len(checkpoints) - 1 and math.dist(torso[:2], checkpoints[index][:2]) <= checkpoints[index][2]:
        index += 1
    return index


def _with_block(blocked, limb, hold_id, until):
    return {**blocked, (limb, hold_id): until}


def _give_up(state, observation):
    """Skip this limb-hold pair for a while and settle where the torso is."""
    move = state.move
    blocked = _with_block(state.blocked, move.limb, move.hold, observation.t + BLOCK_SECONDS)
    return state.enter(Phase.STABILISE, observation, observation.torso, move=None, blocked=blocked)


def _arrived(state, observation):
    move = state.move
    visits = dict(state.visits)
    key = (move.limb, move.hold)
    visits[key] = visits.get(key, 0) + 1
    blocked = state.blocked
    if move.from_hold is not None:
        blocked = _with_block(blocked, move.limb, move.from_hold, observation.t + RETURN_BLOCK_SECONDS)
    return state.enter(Phase.STABILISE, observation, observation.torso, move=None, visits=visits, blocked=blocked)


def _missed(state, observation, command):
    """Go back for the hold the limb came from (torso back to where the move began), else give up."""
    move = state.move
    back = move.from_hold
    if not move.recovering and back is not None and back not in observation.placed:
        command.aim_foot(move.limb, back)
        blocked = _with_block(state.blocked, move.limb, move.hold, observation.t + BLOCK_SECONDS)
        retry = replace(move, hold=back, pose=move.origin, recovering=True, launch_pose=None)
        return state.enter(Phase.REACH, observation, move.origin, move=retry, blocked=blocked)
    if not is_hand(move.limb):
        command.release.append(move.limb)  # stop standing by on a ledge it never reached
    return _give_up(state, observation)


def _stabilise(style, world, state, observation, progress, command):
    if observation.t - state.phase_start < style.settle_seconds:
        return state
    view = PlannerView.for_tick(world, state, observation, progress)
    options = candidates(world, style, view)
    if not options:
        return state.enter(Phase.STABILISE, observation, observation.torso)
    best = options[0]
    previous_hold = None if best.limb is None else observation.placed[best.limb]
    move = replace(best, from_hold=previous_hold, origin=observation.torso)
    state = replace(state, move_log=state.move_log + [(round(observation.t, 3), best.limb, best.hold)])
    if move.is_jump:
        crouch = jump.crouch_pose(world.specs, held_points(view), move.launch_pose, style.jump_crouch_m)
        return state.enter(Phase.CROUCH, observation, crouch, move=move)
    if move.limb is None:
        return state.enter(Phase.REPOSITION, observation, move.pose, move=move)
    if observation.placed[move.limb] is None:
        command.aim_foot(move.limb, move.hold)
        return state.enter(Phase.REACH, observation, move.pose, move=move)
    return state.enter(Phase.PREPARE, observation, prepare_pose(world, style, view, move), move=move)


def _advance(style, world, state, observation, progress, command):
    """Advance the current move by one tick, including release, catch and recovery."""
    elapsed = observation.t - state.phase_start
    match state.phase:
        case Phase.STABILISE:
            return _stabilise(style, world, state, observation, progress, command)
        case Phase.REPOSITION:
            if elapsed >= max(REPOSITION_SETTLE_SECONDS, glide_seconds(state, style)):
                return state.enter(Phase.STABILISE, observation, observation.torso, move=None)
        case Phase.PREPARE:
            return _unload_limb(style, world, state, observation, command, elapsed)
        case Phase.CROUCH:
            if elapsed >= style.prepare_seconds:
                speed = jump.FULL_DRIVE_SPEED_M_PER_S * style.jump_leg_speed
                return state.enter(Phase.DRIVE, observation, state.move.pose, glide_speed=speed)
        case Phase.DRIVE:
            return _drive(style, state, observation, command, elapsed)
        case Phase.REACH:
            if progress.has_caught and not state.move.recovering:
                state, elapsed = _time_after_glide(style, state, observation, elapsed)
            return _finish_reach(style, state, observation, command, elapsed)
    return state


def _unload_limb(style, world, state, observation, command, elapsed):
    if elapsed < style.prepare_seconds:
        return state
    move = state.move
    if observation.loads[move.limb] <= style.release_below_load_fraction * world.weight:
        command.release.append(move.limb)
        command.aim_foot(move.limb, move.hold)
        return state.enter(Phase.REACH, observation, move.pose)
    if elapsed >= 2 * style.prepare_seconds:
        return _give_up(state, observation)
    return state


def _drive(style, state, observation, command, elapsed):
    if state.released_at is not None:
        return _finish_reach(style, state, observation, command, observation.t - state.released_at)
    if elapsed >= style.jump_release_delay_seconds:
        command.release.append(state.move.limb)
        return replace(state, released_at=observation.t)
    return state


def _time_after_glide(style, state, observation, elapsed):
    if state.settled_at is not None:
        return state, observation.t - state.settled_at
    duration = glide_seconds(state, style)
    if elapsed >= max(duration, 1e-9):
        return replace(state, settled_at=observation.t), 0.0
    return state, max(0.0, elapsed - duration)


def _finish_reach(style, state, observation, command, elapsed):
    move = state.move
    on_hold = observation.placed if is_hand(move.limb) else observation.contacts
    if on_hold[move.limb] == move.hold:
        return _arrived(state, observation)
    if elapsed >= (RECOVER_SECONDS if move.recovering else style.reach_timeout_seconds):
        return _missed(state, observation, command)
    if is_hand(move.limb):
        command.grip.append((move.limb, move.hold))
    return state


def _lost_support_after_catch(state, observation, progress):
    if not progress.has_caught or state.phase not in (Phase.PREPARE, Phase.REACH):
        return False
    limb = state.move.limb
    bearing = {other for other, hold_id in enumerate(observation.contacts) if hold_id is not None and other != limb}
    adding = state.phase is Phase.REACH and state.move.from_hold is None
    if adding:
        return not any(is_hand(other) for other in bearing)
    return not keeps_enough_support(bearing)


def _abandon_move(state, observation, command):
    move = state.move
    if state.phase is Phase.REACH and not is_hand(move.limb) and observation.contacts[move.limb] != move.hold:
        command.release.append(move.limb)
    return _give_up(state, observation)
