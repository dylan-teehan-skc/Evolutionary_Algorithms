"""Move choice: which limb goes to which hold (or jumps to it), where the torso should be for it, and how good it is."""
import math
from dataclasses import dataclass, replace
from functools import cache

from src.body.contacts import contact_point, hand_point
from src.body.limbs import is_hand, is_right, limb_root, partner, solve_joint_angles
from src.body.pose_search import nearest_feasible_pose
from src.controller import jump
from src.numeric import limit_to_range

REACH_SLACK_M = 0.35  # a hold this far beyond reach may still come in range by moving the torso
REPOSITION_STEP_M = 0.15
MIN_REPOSITION_M = 0.05
PROGRESS_SCALE_M = 0.3
LOOKAHEAD_MOVES = 4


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


def limb_target(world, limb, hold_id):
    """Where the limb's tip sits on the hold."""
    return contact_point(world["route"].holds[hold_id], limb, world["foot_radius_m"])


def keeps_enough_support(supports):
    """At least one hand and two contacts stay on while a limb moves."""
    return any(is_hand(limb) for limb in supports) and len(supports) >= 2


def held_points(view):
    """{limb: anchor} for every limb on a hold."""
    return {limb: view.anchors[limb] for limb, hold_id in enumerate(view.placed) if hold_id is not None}


def is_blocked(view, limb, hold_id):
    """True while this limb may not try this hold again."""
    return view.blocked.get((limb, hold_id), -1) > view.t


def move_features(world, style, view, limb, hold_id, pose, supports):
    """The features a move is scored on; `supports` maps each staying limb to its hold."""
    holds, specs = world["route"].holds, world["specs"]
    before, after = math.dist(view.pose[:2], view.goal), math.dist(pose[:2], view.goal)
    features = {"progress": limit_to_range((before - after) / PROGRESS_SCALE_M, -1.0, 1.0)}
    if limb is None:
        return dict(features, distance=0.0, capacity=0.0, support=0.0, future=0.0, revisit=0.0,
                    hold_size=0.0, crossing=0.0, extension=0.0)
    spec, hold, target = specs[limb], holds[hold_id], limb_target(world, limb, hold_id)
    features["distance"] = min(1.5, math.dist(view.tips[limb], target) / (spec.upper_length + spec.lower_length))
    features["capacity"] = min(1.0, hold.capacity / (5 * world["weight"]))
    features["support"] = min(1.0, sum(holds[held].capacity for held in supports.values()) / (10 * world["weight"]))
    occupied = set(supports.values()) | {hold_id}
    top_hand_y = max(view.tips[0][1], view.tips[1][1])
    next_holds = sum(1 for other in holds.values() if other.id not in occupied and other.y > top_hand_y
                     and any(math.dist(limb_root(pose, specs[hand]), hand_point(other)) <= specs[hand].reach
                             for hand in (0, 1)))
    features["future"] = min(1.0, next_holds / 4)
    features["revisit"] = min(style.revisit_penalty_cap, view.visits.get((limb, hold_id), 0) / 2)
    features["hold_size"] = limit_to_range((hold.radius - 0.03) / 0.04, 0.0, 1.0)
    other_side = partner(limb)
    crosses = other_side in supports and (target[0] < view.anchors[other_side][0] if is_right(limb)
                                          else target[0] > view.anchors[other_side][0])
    features["crossing"] = 1.0 if crosses else 0.0
    hands = [hand for hand in supports if is_hand(hand)]
    features["extension"] = (sum(min(1.0, math.dist(limb_root(pose, specs[hand]), view.anchors[hand]) / specs[hand].reach)
                                 for hand in hands) / len(hands)) if hands else 0.0
    return features


def move_score(style, view, limb, features, weight):
    """How much the climbing style likes a move with these features."""
    score = (style.progress_weight * features["progress"] - style.reach_distance_penalty * features["distance"]
             + style.hold_strength_weight * features["capacity"] + style.support_strength_weight * features["support"]
             + style.next_holds_weight * features["future"] - style.revisit_penalty * features["revisit"])
    score += (style.big_hold_weight * features["hold_size"] - style.crossing_penalty * features["crossing"]
              + style.straight_arm_bonus * features["extension"])
    if limb is None:
        return score
    score += style.hand_move_bonus if is_hand(limb) else style.foot_move_bonus
    score += style.unloaded_limb_bonus * (1 - min(1.0, view.loads[limb] / weight))
    score += 0.5 * style.right_side_bias * (1 if is_right(limb) else -1)
    return score


def tilt_for(style, pose, target):
    """Torso lean for a reach: positive leans the top toward the side reached to."""
    side = 1 if target[0] >= pose[0] else -1
    return -side * style.reach_tilt_rad


def _option(world, style, view, limb, hold_id, pose, supports):
    features = move_features(world, style, view, limb, hold_id, pose, supports)
    return MoveOption(limb, hold_id, pose, move_score(style, view, limb, features, world["weight"]), features)


def _reach_pose(style, view, specs, support_points, limb, target, solve):
    x, y, angle = view.pose
    targets = {**support_points, limb: target}
    pose = nearest_feasible_pose(specs, targets, (x, y + style.reach_lift_m, tilt_for(style, view.pose, target)),
                  radius=0.45, step=0.075, solve=solve)
    if pose is None and view.has_caught:  # after a catch the body hangs awkwardly: also try a few plain tilts
        for torso_angle in dict.fromkeys((angle, 0.0, -0.3, 0.3)):
            pose = nearest_feasible_pose(specs, targets, (x, y, torso_angle), radius=0.2, step=0.04, solve=solve)
            if pose is not None:
                break
    return pose


def hold_moves(world, style, view, solve):
    """Every legal static move of one limb to a free hold, with its reach pose and score."""
    specs, holds = world["specs"], world["route"].holds
    attached = {limb: hold_id for limb, hold_id in enumerate(view.placed) if hold_id is not None}
    occupied = set(attached.values())
    bearing = ({limb for limb, hold_id in enumerate(view.contacts) if hold_id is not None} if view.has_caught
               else set(attached))
    options = []
    for limb in range(4):
        supports = {other: hold_id for other, hold_id in attached.items() if other != limb}
        bearing_supports = {other for other in supports if other in bearing}
        regrabbing = view.has_caught and limb not in attached and any(is_hand(other) for other in bearing_supports)
        if not regrabbing and not keeps_enough_support(bearing_supports):
            continue
        support_points = {other: view.anchors[other] for other in supports}
        root = limb_root(view.pose, specs[limb])
        for hold_id in sorted(holds):
            if hold_id in occupied or is_blocked(view, limb, hold_id) or (is_hand(limb) and holds[hold_id].kind == "foot"):
                continue
            target = limb_target(world, limb, hold_id)
            if math.dist(root, target) > specs[limb].reach + REACH_SLACK_M:
                continue
            pose = _reach_pose(style, view, specs, support_points, limb, target, solve)
            if pose is not None:
                options.append(_option(world, style, view, limb, hold_id, pose, supports))
    return options


def jump_moves(world, style, view, offered):
    """Hand holds out of static reach that a leg drive could bring within reach; `offered` = pairs already offered."""
    if style.jump_willingness <= 0:
        return []
    holds = world["route"].holds
    attached = {limb: hold_id for limb, hold_id in enumerate(view.placed) if hold_id is not None}
    occupied = set(attached.values())
    held = held_points(view)
    options = []
    for hand in (0, 1):
        supports = {other: hold_id for other, hold_id in attached.items() if other != hand}
        if not jump.can_launch(hand, supports):
            continue
        hand_at = view.anchors[hand] if hand in attached else view.tips[hand]
        for hold_id in sorted(holds):
            if hand not in attached and hold_id != view.armed_jump:
                continue
            if (hold_id in occupied or (hand, hold_id) in offered or is_blocked(view, hand, hold_id)
                    or holds[hold_id].kind == "foot"):
                continue
            target = hand_point(holds[hold_id])
            if target[1] <= hand_at[1]:
                continue
            poses = jump.launch_and_peak(world["specs"], held, view.pose, hand, target)
            if poses is None:
                continue
            launch, peak = poses
            features = move_features(world, style, view, hand, hold_id, peak, supports)
            score = move_score(style, view, hand, features, world["weight"]) - jump.JUMP_COST * (1 - style.jump_willingness)
            options.append(MoveOption(hand, hold_id, jump.drive_target(launch), score, features, True, launch))
    return options


def reposition_move(world, style, view, solve):
    """Shift the torso a step toward the goal keeping every hold, if three or more limbs are on."""
    held = held_points(view)
    if len(held) < 3:
        return None
    x, y, angle = view.pose
    goal_x, goal_y = view.goal
    distance = math.dist((x, y), (goal_x, goal_y)) or 1.0
    prefer = (x + REPOSITION_STEP_M * (goal_x - x) / distance, y + REPOSITION_STEP_M * (goal_y - y) / distance, angle)
    pose = nearest_feasible_pose(world["specs"], held, prefer, radius=0.2, step=0.05, solve=solve)
    if pose is None or math.dist(pose[:2], (x, y)) <= MIN_REPOSITION_M:
        return None
    return _option(world, style, view, None, None, pose, {})


def rank(options):
    """Best score first, then hands before feet, then hold id."""
    return sorted(options, key=lambda option: (-option.score, 9 if option.limb is None else option.limb, option.hold or ""))


def prefer_unlocking(world, style, view, ranked, solve):
    """Move to the front the first of the top foot moves after which a hand could reach a higher hold."""
    holds = world["route"].holds
    highest = max((holds[hold_id].y for limb, hold_id in enumerate(view.placed[:2]) if hold_id is not None),
                  default=view.pose[1])
    for option in ranked[:LOOKAHEAD_MOVES]:
        if option.limb is None or is_hand(option.limb) or option.is_jump:
            continue
        placed, anchors = list(view.placed), list(view.anchors)
        placed[option.limb] = option.hold
        anchors[option.limb] = limb_target(world, option.limb, option.hold)
        after = replace(view, pose=option.pose, placed=placed, contacts=placed, anchors=anchors, tips=anchors)
        if any(is_hand(following.limb) and holds[following.hold].y > highest
               for following in hold_moves(world, style, after, solve)):
            return [option] + [other for other in ranked if other is not option]
    return ranked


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


def prepare_pose(world, style, view, move):
    """Before letting go: a pose keeping every hold, shifted toward the staying supports and lowered by the knee bend."""
    held = held_points(view)
    staying = [held[limb] for limb in held if limb != move.limb]
    centre_x = sum(point[0] for point in staying) / len(staying) if staying else view.pose[0]
    reach_x, reach_y, reach_angle = move.pose
    side = 1 if centre_x >= reach_x else -1
    drop = world["leg_length"] * (1 - math.cos(style.prepare_knee_bend_rad / 2))
    prefer = (reach_x + side * style.prepare_shift_m, reach_y - drop, reach_angle)
    return nearest_feasible_pose(world["specs"], held, prefer, radius=0.45, step=0.05) or view.pose
