"""The controller: choose a move, unweight the limb, let go, reach, attach, settle; or crouch and jump.

control() is pure: (style, world, state, observation, jump progress) -> (new state, Command).
Each tick the phase handler decides what to do (and which grip/release orders to give); motion turns the result into
joint rates.
"""
import math
from dataclasses import dataclass, replace
from enum import Enum

from src.body.limbs import is_hand, limb_specs
from src.controller import jump
from src.controller.interface import Command
from src.controller.motion import glide_seconds, joint_rates, setpoint
from src.controller.planner import (PlannerView, attached_holds, candidates, held_points, keeps_enough_support,
                                    prepare_pose)

BLOCK_SECONDS = 3.0
RETURN_BLOCK_SECONDS = 2.0  # stops a limb dithering straight back to the hold it just left
RECOVER_SECONDS = 1.5
REPOSITION_SETTLE_SECONDS = 0.2
HANG_BELOW_HOLD_M = 0.6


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
    body = config["body_proportions"]
    limb_parts = ("upper_arm", "forearm", "thigh", "shin")
    mass = body["torso"]["mass_kg"] + 2 * sum(body[part]["mass_kg"] for part in limb_parts)
    return {"route": route, "specs": limb_specs(body, config["joint_limits_rad"]),
            "foot_radius_m": body["foot_radius_m"], "weight": mass * -config["physics"]["gravity_m_per_s2"],
            "leg_length": body["thigh"]["length_m"] + body["shin"]["length_m"],
            "max_rate": config["motors"]["max_speed_rad_per_s"], "checkpoints": route.checkpoints}


def start(observation):
    """The controller state at the start of a climb."""
    return ControllerState(Phase.STABILISE, observation.t, observation.torso, observation.torso,
                           tuple(observation.joint_angles), blocked={}, visits={}, move_log=[])


def control(style, world, state, observation, progress):
    """One tick: the new controller state and the Command for the body."""
    state = replace(state, checkpoint=_checkpoint(world["checkpoints"], state.checkpoint, observation.torso))
    orders = {"release": [], "grip": [], "place_foot": []}
    if _lost_support_after_catch(state, observation, progress):
        state = _abandon_move(state, observation, orders)
    else:
        state = PHASE_HANDLERS[state.phase](style, world, state, observation, progress, orders)
    setpoint_pose, _ = setpoint(state, observation.t, style)
    targets, rates = joint_rates(style, world, state, observation, setpoint_pose, _moving_limb(state),
                                 _aim_frame(state, observation, setpoint_pose))
    # the limb about to let go goes slack so its load moves onto the other holds
    slack = [state.move.limb] if state.phase is Phase.PREPARE else []
    return replace(state, joint_targets=tuple(targets)), Command(joint_rates=rates, slack=slack, **orders)


# ---- what the planner aims for ----

def _checkpoint(checkpoints, index, torso):
    """Advance past every checkpoint (x, y, radius) the torso is inside, never past the last."""
    while index < len(checkpoints) - 1 and math.dist(torso[:2], checkpoints[index][:2]) <= checkpoints[index][2]:
        index += 1
    return index


def _goal(world, state, progress):
    """Where the torso is heading: after a catch the post-catch goal, with a jump armed a hang below its hold,
    otherwise the current checkpoint."""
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


# ---- phase transitions ----

def _enter(state, phase, observation, glide_to, **changes):
    """Start a phase now, gliding the torso setpoint from where the torso is to `glide_to`."""
    fresh = {"glide_speed": None, "released_at": None, "settled_at": None}
    return replace(state, phase=phase, phase_start=observation.t, glide_from=observation.torso, glide_to=glide_to,
                   **(fresh | changes))


def _with_block(blocked, limb, hold_id, until):
    return {**blocked, (limb, hold_id): until}


def _place_if_foot(orders, limb, hold_id):
    """A foot is told which ledge it is heading for, so it can stand on it when it gets there."""
    if not is_hand(limb):
        orders["place_foot"].append((limb, hold_id))


def _give_up(state, observation):
    """Skip this limb-hold pair for a while and settle where the torso is."""
    move = state.move
    blocked = _with_block(state.blocked, move.limb, move.hold, observation.t + BLOCK_SECONDS)
    return _enter(state, Phase.STABILISE, observation, observation.torso, move=None, blocked=blocked)


def _arrived(state, observation):
    """Count the visit, block an immediate return to the hold just left, and settle."""
    move = state.move
    visits = {**state.visits, (move.limb, move.hold): state.visits.get((move.limb, move.hold), 0) + 1}
    blocked = state.blocked
    if move.from_hold is not None:
        blocked = _with_block(blocked, move.limb, move.from_hold, observation.t + RETURN_BLOCK_SECONDS)
    return _enter(state, Phase.STABILISE, observation, observation.torso, move=None, visits=visits, blocked=blocked)


def _missed(state, observation, orders):
    """Go back for the hold the limb came from (torso back to where the move began), else give up."""
    move = state.move
    back = move.from_hold
    if not move.recovering and back is not None and back not in observation.placed:
        _place_if_foot(orders, move.limb, back)
        blocked = _with_block(state.blocked, move.limb, move.hold, observation.t + BLOCK_SECONDS)
        retry = replace(move, hold=back, pose=move.origin, recovering=True, is_jump=False)
        return _enter(state, Phase.REACH, observation, move.origin, move=retry, blocked=blocked)
    if not is_hand(move.limb):
        orders["release"].append(move.limb)  # stop standing by on a ledge it never reached
    return _give_up(state, observation)


# ---- phase handlers ----

def _stabilise(style, world, state, observation, progress, orders):
    """Wait to settle, then pick the best move and start it."""
    if observation.t - state.phase_start < style.settle_seconds:
        return state
    view = _planner_view(world, state, observation, progress)
    options = candidates(world, style, view)
    if not options:
        return _enter(state, Phase.STABILISE, observation, observation.torso)
    best = options[0]
    state = replace(state, move_log=state.move_log + [(round(observation.t, 3), best.limb, best.hold)])
    return _begin(style, world, state, observation, view, _move_from(best, observation), orders)


def _move_from(option, observation):
    from_hold = None if option.limb is None else observation.placed[option.limb]
    return Move(option.limb, option.hold, option.pose, from_hold, observation.torso, option.is_jump,
                option.launch_pose)


def _begin(style, world, state, observation, view, move, orders):
    """The first phase of a move: crouch for a jump, glide for a torso move, reach if the limb is already free,
    otherwise prepare to let go."""
    if move.is_jump:
        crouch = jump.crouch_pose(world["specs"], held_points(view), move.launch_pose, style.jump_crouch_m)
        return _enter(state, Phase.CROUCH, observation, crouch, move=move)
    if move.limb is None:
        return _enter(state, Phase.REPOSITION, observation, move.pose, move=move)
    if observation.placed[move.limb] is None:
        _place_if_foot(orders, move.limb, move.hold)
        return _enter(state, Phase.REACH, observation, move.pose, move=move)
    return _enter(state, Phase.PREPARE, observation, prepare_pose(world, style, view, move), move=move)


def _reposition(style, world, state, observation, progress, orders):
    _, arrived = setpoint(state, observation.t, style)
    if arrived and observation.t - state.phase_start >= REPOSITION_SETTLE_SECONDS:
        return _enter(state, Phase.STABILISE, observation, observation.torso, move=None)
    return state


def _prepare(style, world, state, observation, progress, orders):
    """Shift weight off the limb; let go once it carries little enough, or give up after twice the time."""
    elapsed, move = observation.t - state.phase_start, state.move
    if elapsed < style.prepare_seconds:
        return state
    if observation.loads[move.limb] <= style.release_below_load_fraction * world["weight"]:
        orders["release"].append(move.limb)
        _place_if_foot(orders, move.limb, move.hold)
        return _enter(state, Phase.REACH, observation, move.pose)
    if elapsed >= 2 * style.prepare_seconds:
        return _give_up(state, observation)
    return state


def _reach(style, world, state, observation, progress, orders):
    """Drive the free limb to its hold until it is on, or the reach times out."""
    move = state.move
    state, elapsed = _reach_clock(style, state, observation, progress)
    if _on_target(observation, move):
        return _arrived(state, observation)
    if elapsed >= (RECOVER_SECONDS if move.recovering else style.reach_timeout_seconds):
        return _missed(state, observation, orders)
    if is_hand(move.limb):
        orders["grip"].append((move.limb, move.hold))
    return state


def _on_target(observation, move):
    """A hand counts once it grips; a foot only once its ledge bears its weight."""
    on_hold = observation.placed if is_hand(move.limb) else observation.contacts
    return on_hold[move.limb] == move.hold


def _reach_clock(style, state, observation, progress):
    """(state, seconds the reach has had). After a catch the clock starts only once the torso is in place."""
    elapsed = observation.t - state.phase_start
    if not progress.has_caught or state.move.recovering:
        return state, elapsed
    _, arrived = setpoint(state, observation.t, style)
    if arrived and state.settled_at is None:
        state = replace(state, settled_at=observation.t)
    if state.settled_at is not None:
        return state, observation.t - state.settled_at
    return state, max(0.0, elapsed - glide_seconds(state, style))


def _crouch(style, world, state, observation, progress, orders):
    if observation.t - state.phase_start >= style.prepare_seconds:
        return _enter(state, Phase.DRIVE, observation, state.move.pose, glide_speed=jump.drive_speed(style))
    return state


def _drive(style, world, state, observation, progress, orders):
    """Legs drive the torso up; after the release delay the hand lets go and grabs for the hold."""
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


# ---- safety after a catch, and what motion needs to know ----

def _lost_support_after_catch(state, observation, progress):
    """After a catch, True once the other limbs no longer bear enough weight for this move to go on."""
    if not progress.has_caught or state.phase not in (Phase.PREPARE, Phase.REACH):
        return False
    bearing = set(attached_holds(observation.contacts)) - {state.move.limb}
    adding_a_limb = state.phase is Phase.REACH and state.move.from_hold is None
    if adding_a_limb:
        return not any(is_hand(limb) for limb in bearing)
    return not keeps_enough_support(bearing)


def _abandon_move(state, observation, orders):
    move = state.move
    if state.phase is Phase.REACH and not is_hand(move.limb) and observation.contacts[move.limb] != move.hold:
        orders["release"].append(move.limb)
    return _give_up(state, observation)


def _moving_limb(state):
    """The limb travelling to a hold this tick, if any."""
    if state.phase is Phase.REACH or (state.phase is Phase.DRIVE and state.released_at is not None):
        return state.move.limb
    return None


def _aim_frame(state, observation, setpoint_pose):
    """The torso pose a moving limb aims from. A leg drive's setpoint races ahead of the body, so a jumping hand aims
    from where the torso really is."""
    return observation.torso if state.phase is Phase.DRIVE else setpoint_pose
