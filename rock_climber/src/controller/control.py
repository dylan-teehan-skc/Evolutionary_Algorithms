"""The controller: choose a move, unweight the limb, let go, reach, attach, settle; or crouch and jump.

control() is pure: (style, world, state, observation, jump progress) -> (new state, Command).
"""
import math
from dataclasses import dataclass, replace
from enum import Enum

from src.body.limbs import is_hand, limb_root, limb_specs, solve_joint_angles_toward
from src.controller import jump
from src.controller.interface import Command
from src.controller.motors import hold_rates, servo, twist_toward
from src.controller.planner import (PlannerView, candidates, held_points, keeps_enough_support, limb_target,
                                    prepare_pose)

BASE_SPEED_M_PER_S = 0.5
TURN_SPEED_RAD_PER_S = 1.0
FOOT_HOVER_M = 0.06
FOOT_PRESS_M = 0.015  # aiming just below the ledge's rest point makes the foot load it
FOOT_OVER_LEDGE_M = 0.03
BLOCK_SECONDS = 3.0
RETURN_BLOCK_SECONDS = 2.0  # stops a limb dithering straight back to the hold it just left
RECOVER_SECONDS = 1.5
REPOSITION_SETTLE_SECONDS = 0.2
TORSO_GAIN_PER_S = 4.0
HANG_BELOW_HOLD_M = 0.6
FLAG_OUT_M, FLAG_DROP_M = 0.45, 0.5


class Phase(Enum):
    STABILISE = "stabilise"
    REPOSITION = "reposition"
    PREPARE = "prepare"
    REACH = "reach"
    CROUCH = "crouch"
    DRIVE = "drive"


@dataclass(frozen=True, slots=True)
class Move:
    limb: int | None
    hold: str | None
    pose: tuple
    from_hold: str | None
    origin: tuple
    is_jump: bool = False
    launch_pose: tuple | None = None
    recovering: bool = False


@dataclass(frozen=True, slots=True)
class ControllerState:
    phase: Phase
    phase_start: float
    glide_from: tuple
    glide_to: tuple
    joint_targets: tuple
    blocked: dict
    visits: dict
    move_log: list
    move: Move | None = None
    checkpoint: int = 0
    glide_speed: float | None = None
    released_at: float | None = None
    settled_at: float | None = None


def make_world(config, route):
    """The fixed facts the controller needs about its body and the wall."""
    body = config["body"]
    mass = body["torso"]["mass_kg"] + 2 * sum(body[part]["mass_kg"] for part in ("upper_arm", "forearm", "thigh", "shin"))
    return {"route": route, "specs": limb_specs(body), "foot_radius_m": body["foot_radius_m"],
            "weight": mass * -body["gravity_m_per_s2"], "leg_length": body["thigh"]["length_m"] + body["shin"]["length_m"],
            "max_rate": body["motor_max_speed_rad_per_s"], "checkpoints": route.checkpoints}


def start(observation):
    """The controller state at the start of a climb."""
    return ControllerState(Phase.STABILISE, observation.t, observation.torso, observation.torso,
                           tuple(observation.joint_angles), blocked={}, visits={}, move_log=[])


def _torso_speed(state, style):
    return state.glide_speed or BASE_SPEED_M_PER_S * style.torso_speed_scale


def glide_seconds(state, style):
    """Time the torso setpoint takes from glide_from to glide_to."""
    start_pose, end_pose = state.glide_from, state.glide_to
    return max(math.dist(start_pose[:2], end_pose[:2]) / _torso_speed(state, style),
               abs(end_pose[2] - start_pose[2]) / (TURN_SPEED_RAD_PER_S * style.torso_speed_scale))


def setpoint(state, t, style):
    """(torso setpoint pose at time t, whether it has arrived)."""
    fraction = min(1.0, (t - state.phase_start) / max(glide_seconds(state, style), 1e-9))
    return tuple(x + fraction * (y - x) for x, y in zip(state.glide_from, state.glide_to)), fraction >= 1.0


def _checkpoint(checkpoints, index, torso):
    while index < len(checkpoints) - 1 and math.dist(torso[:2], checkpoints[index][:2]) <= checkpoints[index][2]:
        index += 1
    return index


def _goal(world, state, progress):
    if progress.has_caught:
        return progress.goal_after_catch
    if progress.armed_jump is not None:
        hold = world["route"].holds[progress.armed_jump]
        return hold.x, hold.y - HANG_BELOW_HOLD_M
    return world["checkpoints"][state.checkpoint][:2]


def _planner_view(world, state, observation, progress):
    return PlannerView(observation.t, observation.torso, observation.placed, observation.contacts, observation.loads,
                       observation.tips, observation.anchors, _goal(world, state, progress), state.blocked,
                       state.visits, progress.armed_jump, progress.has_caught)


def _enter(state, phase, observation, glide_to, **changes):
    fresh = {"glide_speed": None, "released_at": None, "settled_at": None}
    return replace(state, phase=phase, phase_start=observation.t, glide_from=observation.torso, glide_to=glide_to,
                   **(fresh | changes))


def _with_block(blocked, limb, hold_id, until):
    return {**blocked, (limb, hold_id): until}


def _give_up(state, observation):
    """Skip this limb-hold pair for a while and settle where the torso is."""
    move = state.move
    blocked = _with_block(state.blocked, move.limb, move.hold, observation.t + BLOCK_SECONDS)
    return _enter(state, Phase.STABILISE, observation, observation.torso, move=None, blocked=blocked)


def _arrived(state, observation):
    move = state.move
    visits = dict(state.visits)
    visits[(move.limb, move.hold)] = visits.get((move.limb, move.hold), 0) + 1
    blocked = state.blocked
    if move.from_hold is not None:
        blocked = _with_block(blocked, move.limb, move.from_hold, observation.t + RETURN_BLOCK_SECONDS)
    return _enter(state, Phase.STABILISE, observation, observation.torso, move=None, visits=visits, blocked=blocked)


def _missed(state, observation, orders):
    """Go back for the hold the limb came from (torso back to where the move began), else give up."""
    move = state.move
    back = move.from_hold
    if not move.recovering and back is not None and back not in observation.placed:
        if not is_hand(move.limb):
            orders["place_foot"].append((move.limb, back))
        blocked = _with_block(state.blocked, move.limb, move.hold, observation.t + BLOCK_SECONDS)
        retry = replace(move, hold=back, pose=move.origin, recovering=True, is_jump=False)
        return _enter(state, Phase.REACH, observation, move.origin, move=retry, blocked=blocked)
    if not is_hand(move.limb):
        orders["release"].append(move.limb)  # stop standing by on a ledge it never reached
    return _give_up(state, observation)


def _stabilise(style, world, state, observation, progress, orders):
    if observation.t - state.phase_start < style.settle_seconds:
        return state
    view = _planner_view(world, state, observation, progress)
    options = candidates(world, style, view)
    if not options:
        return _enter(state, Phase.STABILISE, observation, observation.torso)
    best = options[0]
    move = Move(best.limb, best.hold, best.pose, None if best.limb is None else observation.placed[best.limb],
                observation.torso, best.is_jump, best.launch_pose)
    state = replace(state, move_log=state.move_log + [(round(observation.t, 3), best.limb, best.hold)])
    if move.is_jump:
        crouch = jump.crouch_pose(world["specs"], held_points(view), move.launch_pose, style.jump_crouch_m)
        return _enter(state, Phase.CROUCH, observation, crouch, move=move)
    if move.limb is None:
        return _enter(state, Phase.REPOSITION, observation, move.pose, move=move)
    if observation.placed[move.limb] is None:
        if not is_hand(move.limb):
            orders["place_foot"].append((move.limb, move.hold))
        return _enter(state, Phase.REACH, observation, move.pose, move=move)
    return _enter(state, Phase.PREPARE, observation, prepare_pose(world, style, view, move), move=move)


def _reposition(style, world, state, observation, progress, orders):
    _, arrived = setpoint(state, observation.t, style)
    if arrived and observation.t - state.phase_start >= REPOSITION_SETTLE_SECONDS:
        return _enter(state, Phase.STABILISE, observation, observation.torso, move=None)
    return state


def _prepare(style, world, state, observation, progress, orders):
    elapsed, move = observation.t - state.phase_start, state.move
    if elapsed < style.prepare_seconds:
        return state
    if observation.loads[move.limb] <= style.release_below_load_fraction * world["weight"]:
        orders["release"].append(move.limb)
        if not is_hand(move.limb):
            orders["place_foot"].append((move.limb, move.hold))
        return _enter(state, Phase.REACH, observation, move.pose)
    if elapsed >= 2 * style.prepare_seconds:
        return _give_up(state, observation)
    return state


def _reach(style, world, state, observation, progress, orders):
    move = state.move
    on_hold = observation.placed if is_hand(move.limb) else observation.contacts
    timeout = RECOVER_SECONDS if move.recovering else style.reach_timeout_seconds
    elapsed = observation.t - state.phase_start
    if progress.has_caught and not move.recovering:  # after a catch the clock starts once the torso is in place
        _, arrived = setpoint(state, observation.t, style)
        if arrived and state.settled_at is None:
            state = replace(state, settled_at=observation.t)
        elapsed = (observation.t - state.settled_at if state.settled_at is not None
                   else max(0.0, elapsed - glide_seconds(state, style)))
    if on_hold[move.limb] == move.hold:
        return _arrived(state, observation)
    if elapsed >= timeout:
        return _missed(state, observation, orders)
    if is_hand(move.limb):
        orders["grip"].append((move.limb, move.hold))
    return state


def _crouch(style, world, state, observation, progress, orders):
    if observation.t - state.phase_start >= style.prepare_seconds:
        return _enter(state, Phase.DRIVE, observation, state.move.pose, glide_speed=jump.drive_speed(style))
    return state


def _drive(style, world, state, observation, progress, orders):
    move = state.move
    if state.released_at is None:
        if observation.t - state.phase_start >= style.jump_release_delay_seconds:
            orders["release"].append(move.limb)
            return replace(state, released_at=observation.t)
        return state
    if observation.placed[move.limb] == move.hold:
        return _arrived(state, observation)
    if observation.t - state.released_at >= style.reach_timeout_seconds:
        return _missed(state, observation, orders)
    orders["grip"].append((move.limb, move.hold))
    return state


PHASE_HANDLERS = {Phase.STABILISE: _stabilise, Phase.REPOSITION: _reposition, Phase.PREPARE: _prepare,
                  Phase.REACH: _reach, Phase.CROUCH: _crouch, Phase.DRIVE: _drive}


def _lost_support_after_catch(state, observation, progress):
    if not progress.has_caught or state.phase not in (Phase.PREPARE, Phase.REACH):
        return False
    limb = state.move.limb
    bearing = {other for other, hold_id in enumerate(observation.contacts) if hold_id is not None and other != limb}
    adding = state.phase is Phase.REACH and state.move.from_hold is None
    return not (any(is_hand(other) for other in bearing) if adding else keeps_enough_support(bearing))


def _abandon_move(state, observation, orders):
    move = state.move
    if state.phase is Phase.REACH and not is_hand(move.limb) and observation.contacts[move.limb] != move.hold:
        orders["release"].append(move.limb)
    return _give_up(state, observation)


def _moving_limb(state):
    if state.phase is Phase.REACH or (state.phase is Phase.DRIVE and state.released_at is not None):
        return state.move.limb
    return None


def _aim(world, state, observation, limb):
    target = limb_target(world, limb, state.move.hold)
    if is_hand(limb):
        return target
    tip = observation.tips[limb]
    # below the ledge: come up beside it to a point above; above it: step straight down onto it
    above = tip[1] >= target[1] - FOOT_PRESS_M or (abs(tip[0] - target[0]) <= FOOT_OVER_LEDGE_M
                                                   and tip[1] >= target[1] - FOOT_HOVER_M)
    return (target[0], target[1] - FOOT_PRESS_M) if above else (target[0], target[1] + FOOT_HOVER_M)


def _counterbalance(style, world, observation, setpoint_pose, hold, targets):
    """During a hand reach, each free leg swings out on the side away from the reach."""
    if style.free_leg_counterbalance <= 0:
        return targets
    away = -1 if hold.x >= setpoint_pose[0] else 1
    for foot in (2, 3):
        if observation.placed[foot] is None:
            spec = world["specs"][foot]
            hip_x, hip_y = limb_root(setpoint_pose, spec)
            target = (hip_x + away * FLAG_OUT_M * style.free_leg_counterbalance, hip_y - FLAG_DROP_M)
            solved = solve_joint_angles_toward(setpoint_pose, spec, target, (
                observation.joint_angles[2 * foot], observation.joint_angles[2 * foot + 1]))
            if solved is not None:
                targets[2 * foot:2 * foot + 2] = solved
    return targets


def _free_limb_targets(style, world, state, observation, setpoint_pose):
    targets = list(state.joint_targets)
    moving = _moving_limb(state)
    if moving is not None:
        angles = (observation.joint_angles[2 * moving], observation.joint_angles[2 * moving + 1])
        # a leg drive's setpoint races ahead of the body, so a jumping hand aims from where the torso really is
        frame = observation.torso if state.phase is Phase.DRIVE else setpoint_pose
        solved = solve_joint_angles_toward(frame, world["specs"][moving], _aim(world, state, observation, moving), angles)
        if solved is not None:
            targets[2 * moving:2 * moving + 2] = solved
        if is_hand(moving):
            hold = world["route"].holds[state.move.hold]
            targets = _counterbalance(style, world, observation, setpoint_pose, hold, targets)
    return targets, moving


def _joint_rates(style, world, state, observation, setpoint_pose):
    """Supports: rates for one rigid torso motion toward the setpoint. Free limbs: servo toward their targets."""
    targets, moving = _free_limb_targets(style, world, state, observation, setpoint_pose)
    twist = twist_toward(observation.torso, setpoint_pose, TORSO_GAIN_PER_S, _torso_speed(state, style),
                         TURN_SPEED_RAD_PER_S * style.torso_speed_scale)
    rates, support_joints = [0.0] * 8, []
    for limb, spec in enumerate(world["specs"]):
        joints = slice(2 * limb, 2 * limb + 2)
        angles, speeds = observation.joint_angles[joints], observation.joint_speeds[joints]
        if observation.placed[limb] is not None and limb != moving:
            rates[joints] = hold_rates(observation.torso, twist, spec, angles, observation.anchors[limb])
            targets[joints] = angles
            support_joints += [2 * limb, 2 * limb + 1]
        else:
            stiffness, smoothing = ((style.arm_stiffness, style.arm_smoothing) if is_hand(limb)
                                    else (style.leg_stiffness, style.leg_smoothing))
            rates[joints] = [servo(targets[joint], angle, speed, stiffness, smoothing, world["max_rate"])
                             for joint, angle, speed in zip(range(2 * limb, 2 * limb + 2), angles, speeds)]
    fastest = max([abs(rates[joint]) for joint in support_joints] + [0.0])
    if fastest > world["max_rate"]:  # scale supports together: clipping one joint alone would make them fight
        for joint in support_joints:
            rates[joint] *= world["max_rate"] / fastest
    return targets, rates


def control(style, world, state, observation, progress):
    """One tick: the new controller state and the Command for the body."""
    state = replace(state, checkpoint=_checkpoint(world["checkpoints"], state.checkpoint, observation.torso))
    orders = {"release": [], "grip": [], "place_foot": []}
    if _lost_support_after_catch(state, observation, progress):
        state = _abandon_move(state, observation, orders)
    else:
        state = PHASE_HANDLERS[state.phase](style, world, state, observation, progress, orders)
    setpoint_pose, _ = setpoint(state, observation.t, style)
    targets, rates = _joint_rates(style, world, state, observation, setpoint_pose)
    # the limb about to let go goes slack so its load moves onto the other holds
    slack = [state.move.limb] if state.phase is Phase.PREPARE else []
    return replace(state, joint_targets=tuple(targets)), Command(joint_rates=rates, slack=slack, **orders)
