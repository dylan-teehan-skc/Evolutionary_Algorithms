"""Move choice: which limb goes to which hold (or jumps to it), where the torso should be for it, and how good it is.

How good a move is lives in move_scoring; this module finds the legal moves and ranks them.
"""
import math
from dataclasses import dataclass, replace
from functools import cache

from src.body.contacts import hand_point
from src.body.limbs import is_hand, limb_root, solve_joint_angles
from src.body.pose_search import nearest_feasible_pose
from src.controller import jump
from src.controller.move_scoring import HANDS, limb_target, move_features, move_score

LIMBS = range(4)
REACH_SLACK_M = 0.35  # a hold this far beyond reach may still come in range by moving the torso
REPOSITION_STEP_M = 0.15
MIN_REPOSITION_M = 0.05
LOOKAHEAD_MOVES = 4
CAUGHT_TILTS_RAD = (0.0, -0.3, 0.3)


@dataclass(frozen=True, slots=True)
class PlannerView:
    """What the planner sees when it chooses a move."""
    t: float
    pose: tuple
    placed: list
    contacts: list
    loads: list
    tips: list
    anchors: list
    goal: tuple
    blocked: dict
    visits: dict
    armed_jump: str | None = None
    has_caught: bool = False


@dataclass(frozen=True, slots=True)
class MoveOption:
    limb: int | None  # None: move only the torso
    hold: str | None
    pose: tuple
    score: float
    features: dict
    is_jump: bool = False
    launch_pose: tuple | None = None


# ---- small facts about the stance ----

def attached_holds(placed):
    """{limb: hold id} for every limb on a hold, from a per-limb list such as `placed` or `contacts`."""
    return {limb: hold_id for limb, hold_id in enumerate(placed) if hold_id is not None}


def held_points(view):
    """{limb: anchor} for every limb on a hold."""
    return {limb: view.anchors[limb] for limb in attached_holds(view.placed)}


def keeps_enough_support(supports):
    """At least one hand and two contacts stay on while a limb moves."""
    return any(is_hand(limb) for limb in supports) and len(supports) >= 2


def is_blocked(view, limb, hold_id):
    """True while this limb may not try this hold again."""
    return view.blocked.get((limb, hold_id), -1) > view.t


def _without(attached, limb):
    """The other limbs' holds: what stays on while `limb` moves."""
    return {other: hold_id for other, hold_id in attached.items() if other != limb}


def _may_try(view, limb, hold, occupied):
    """True if the hold is free, not blocked for this limb, and (for a hand) not a foot-only hold."""
    return not (hold.id in occupied or is_blocked(view, limb, hold.id) or (is_hand(limb) and hold.is_foot_only))


def _option(world, style, view, limb, hold_id, pose, supports):
    features = move_features(world, style, view, limb, hold_id, pose, supports)
    return MoveOption(limb, hold_id, pose, move_score(style, view, limb, features, world["weight"]), features)


# ---- static moves: one limb to a free hold ----

def hold_moves(world, style, view, solve):
    """Every legal static move of one limb to a free hold, with its reach pose and score."""
    attached = attached_holds(view.placed)
    occupied = set(attached.values())
    bearing = _bearing_limbs(view, attached)
    options = []
    for limb in LIMBS:
        supports = _without(attached, limb)
        if _limb_may_move(view, limb, attached, bearing, supports):
            options += _moves_of_limb(world, style, view, solve, limb, supports, occupied)
    return options


def _bearing_limbs(view, attached):
    """Limbs carrying weight. After a catch only real contacts count: a foot may be placed yet hang free."""
    return set(attached_holds(view.contacts)) if view.has_caught else set(attached)


def _limb_may_move(view, limb, attached, bearing, supports):
    """Enough weight-bearing support stays on, or (after a catch) a free limb is regrabbing while a hand holds."""
    bearing_supports = {other for other in supports if other in bearing}
    regrabbing = view.has_caught and limb not in attached and any(is_hand(other) for other in bearing_supports)
    return regrabbing or keeps_enough_support(bearing_supports)


def _moves_of_limb(world, style, view, solve, limb, supports, occupied):
    support_points = {other: view.anchors[other] for other in supports}
    options = []
    for hold_id, target in _targets_in_range(world, view, limb, occupied):
        pose = _reach_pose(style, view, world["specs"], support_points, limb, target, solve)
        if pose is not None:
            options.append(_option(world, style, view, limb, hold_id, pose, supports))
    return options


def _targets_in_range(world, view, limb, occupied):
    """(hold id, tip target) for each hold this limb may try that it could reach if the torso moved a little."""
    spec, holds = world["specs"][limb], world["route"].holds
    root = limb_root(view.pose, spec)
    for hold_id in sorted(holds):
        if not _may_try(view, limb, holds[hold_id], occupied):
            continue
        target = limb_target(world, limb, hold_id)
        if math.dist(root, target) <= spec.reach + REACH_SLACK_M:
            yield hold_id, target


def tilt_for(style, pose, target):
    """Torso lean for a reach: positive leans the top toward the side reached to."""
    side = 1 if target[0] >= pose[0] else -1
    return -side * style.reach_tilt_rad


def _reach_pose(style, view, specs, support_points, limb, target, solve):
    """A torso pose from which every support and the target are in reach, or None."""
    x, y, angle = view.pose
    targets = {**support_points, limb: target}
    prefer = (x, y + style.reach_lift_m, tilt_for(style, view.pose, target))
    pose = nearest_feasible_pose(specs, targets, prefer, radius=0.45, step=0.075, solve=solve)
    if pose is not None or not view.has_caught:
        return pose
    # after a catch the body hangs awkwardly: also try the current lean and a few plain tilts, nearer by
    for torso_angle in dict.fromkeys((angle, *CAUGHT_TILTS_RAD)):
        pose = nearest_feasible_pose(specs, targets, (x, y, torso_angle), radius=0.2, step=0.04, solve=solve)
        if pose is not None:
            return pose
    return None


# ---- jump moves: a hand to a hold only a leg drive brings within reach ----

def jump_moves(world, style, view, offered):
    """Hand holds out of static reach that a leg drive could bring within reach; `offered` = pairs already offered."""
    if style.jump_willingness <= 0:
        return []
    attached = attached_holds(view.placed)
    options = []
    for hand in HANDS:
        supports = _without(attached, hand)
        if jump.can_launch(hand, supports):
            options += _jumps_of_hand(world, style, view, hand, supports, attached, offered)
    return options


def _jumps_of_hand(world, style, view, hand, supports, attached, offered):
    holds, held = world["route"].holds, held_points(view)
    hand_at = view.anchors[hand] if hand in attached else view.tips[hand]
    options = []
    for hold_id in _jump_targets(world, view, hand, attached, offered):
        target = hand_point(holds[hold_id])
        if target[1] <= hand_at[1]:
            continue  # jumps only go up
        poses = jump.launch_and_peak(world["specs"], held, view.pose, hand, target)
        if poses is not None:
            options.append(_jump_option(world, style, view, hand, hold_id, supports, *poses))
    return options


def _jump_targets(world, view, hand, attached, offered):
    """Holds this hand may jump to: a hand already off may only go for the armed jump."""
    holds, occupied = world["route"].holds, set(attached.values())
    hand_is_off = hand not in attached
    return [hold_id for hold_id in sorted(holds)
            if not (hand_is_off and hold_id != view.armed_jump)
            and (hand, hold_id) not in offered and _may_try(view, hand, holds[hold_id], occupied)]


def _jump_option(world, style, view, hand, hold_id, supports, launch, peak):
    """A jump is scored from its peak pose, handicapped unless the style is willing to jump."""
    features = move_features(world, style, view, hand, hold_id, peak, supports)
    score = move_score(style, view, hand, features, world["weight"]) - jump.JUMP_COST * (1 - style.jump_willingness)
    return MoveOption(hand, hold_id, jump.drive_target(launch), score, features, is_jump=True, launch_pose=launch)


# ---- torso-only move ----

def reposition_move(world, style, view, solve):
    """Shift the torso a step toward the goal keeping every hold, if three or more limbs are on."""
    held = held_points(view)
    if len(held) < 3:
        return None
    pose = nearest_feasible_pose(world["specs"], held, _step_toward_goal(view), radius=0.2, step=0.05, solve=solve)
    if pose is None or math.dist(pose[:2], view.pose[:2]) <= MIN_REPOSITION_M:
        return None
    return _option(world, style, view, None, None, pose, {})


def _step_toward_goal(view):
    x, y, angle = view.pose
    goal_x, goal_y = view.goal
    distance = math.dist((x, y), view.goal) or 1.0
    return x + REPOSITION_STEP_M * (goal_x - x) / distance, y + REPOSITION_STEP_M * (goal_y - y) / distance, angle


# ---- ranking ----

def candidates(world, style, view):
    """Every legal move, best first."""
    specs = world["specs"]
    solve = cache(lambda pose, limb, target: solve_joint_angles(pose, specs[limb], target))  # one decision only
    options = hold_moves(world, style, view, solve)
    options += jump_moves(world, style, view, {(option.limb, option.hold) for option in options})
    reposition = reposition_move(world, style, view, solve)
    if reposition is not None:
        options.append(reposition)
    ranked = rank(options)
    return prefer_unlocking(world, style, view, ranked, solve) if view.has_caught else ranked


def rank(options):
    """Best score first, then hands before feet, then hold id."""
    return sorted(options, key=_rank_key)


def _rank_key(option):
    torso_only_last = 9 if option.limb is None else option.limb
    return -option.score, torso_only_last, option.hold or ""


def prefer_unlocking(world, style, view, ranked, solve):
    """Move to the front the first of the top foot moves after which a hand could reach a higher hold."""
    highest = _highest_hand_hold_y(world, view)
    for option in ranked[:LOOKAHEAD_MOVES]:
        if _is_static_foot_move(option) and _unlocks_higher_hand_hold(world, style, view, option, highest, solve):
            return [option] + [other for other in ranked if other is not option]
    return ranked


def _highest_hand_hold_y(world, view):
    holds = world["route"].holds
    hand_hold_heights = [holds[hold_id].y for hold_id in view.placed[:2] if hold_id is not None]
    return max(hand_hold_heights, default=view.pose[1])


def _is_static_foot_move(option):
    return option.limb is not None and not is_hand(option.limb) and not option.is_jump


def _unlocks_higher_hand_hold(world, style, view, option, highest, solve):
    holds = world["route"].holds
    following = hold_moves(world, style, _view_after(world, view, option), solve)
    return any(is_hand(move.limb) and holds[move.hold].y > highest for move in following)


def _view_after(world, view, option):
    """The view once this move is done: the limb on its hold and the torso in the move's pose."""
    placed, anchors = list(view.placed), list(view.anchors)
    placed[option.limb] = option.hold
    anchors[option.limb] = limb_target(world, option.limb, option.hold)
    return replace(view, pose=option.pose, placed=placed, contacts=placed, anchors=anchors, tips=anchors)


# ---- the pose before letting go ----

def prepare_pose(world, style, view, move):
    """Before letting go: a pose keeping every hold, shifted toward the staying supports and lowered by the knee bend."""
    held = held_points(view)
    reach_x, reach_y, reach_angle = move.pose
    side = 1 if _staying_centre_x(view, held, move.limb) >= reach_x else -1
    drop = world["leg_length"] * (1 - math.cos(style.prepare_knee_bend_rad / 2))
    prefer = (reach_x + side * style.prepare_shift_m, reach_y - drop, reach_angle)
    return nearest_feasible_pose(world["specs"], held, prefer, radius=0.45, step=0.05) or view.pose


def _staying_centre_x(view, held, moving_limb):
    """Mean x of the holds that stay on, or the torso's x if none do."""
    staying_x = [point[0] for limb, point in held.items() if limb != moving_limb]
    return sum(staying_x) / len(staying_x) if staying_x else view.pose[0]
