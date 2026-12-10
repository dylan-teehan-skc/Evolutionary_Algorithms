"""Choose which limb to move, its next hold and the torso pose for the move."""
import math
from dataclasses import dataclass, replace
from functools import cache

from src.body.contacts import contact_point
from src.body.limbs import is_hand, limb_root, solve_joint_angles
from src.body.pose_search import nearest_feasible_pose
from src.controller import jump
from src.controller.interface import Move
from src.controller.move_scoring import move_score

REACH_SLACK_M = 0.35  # a hold this far beyond reach may still come in range by moving the torso
REPOSITION_STEP_M = 0.15
MIN_REPOSITION_M = 0.05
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

    @classmethod
    def for_tick(cls, world, state, observation, progress):
        return cls(t=observation.t, pose=observation.torso, placed=observation.placed, contacts=observation.contacts,
                   loads=observation.loads, tips=observation.tips, anchors=observation.anchors,
                   goal=_next_goal(world, state, progress), blocked=state.blocked, visits=state.visits,
                   armed_jump=progress.armed_jump, has_caught=progress.has_caught)


def _next_goal(world, state, progress):
    if progress.has_caught:
        return progress.goal_after_catch
    if progress.armed_jump is not None:
        return jump.hanging_pose_target(world.route.holds[progress.armed_jump])
    return world.route.checkpoints[state.checkpoint][:2]


def candidates(world, style, view):
    """Every legal move, best first."""
    specs = world.specs
    solve = cache(lambda pose, limb, target: solve_joint_angles(pose, specs[limb], target))  # one decision only
    options = list(reaches(world, style, view, solve))
    reachable = {(move.limb, move.hold) for move in options}
    options.extend(jumps(world, style, view, reachable))
    reposition = reposition_move(world, style, view, solve)
    if reposition is not None:
        options.append(reposition)
    ranked = sorted(options, key=lambda m: (-m.score, 4 if m.limb is None else m.limb, m.hold or ""))
    return prefer_unlocking(world, style, view, ranked, solve) if view.has_caught else ranked


def limb_target(world, limb, hold_id):
    """Where the limb's tip sits on the hold."""
    return contact_point(world.route.holds[hold_id], limb, world.foot_radius_m)


def keeps_enough_support(supports):
    """At least one hand and two contacts stay on while a limb moves."""
    return any(is_hand(limb) for limb in supports) and len(supports) >= 2


def held_points(view):
    """{limb: anchor} for every limb on a hold."""
    return {limb: view.anchors[limb] for limb, hold_id in enumerate(view.placed) if hold_id is not None}


def available_holds(world, view, limb):
    for hold_id in sorted(world.route.holds):
        if hold_id in view.placed or view.blocked.get((limb, hold_id), -1) > view.t:
            continue
        hold = world.route.holds[hold_id]
        if is_hand(limb) and hold.is_foot_only:
            continue
        yield hold


def supports_for(view, moving_limb):
    return {limb: hold for limb, hold in enumerate(view.placed) if limb != moving_limb and hold is not None}


def _option(world, style, view, limb, hold_id, pose, supports):
    score = move_score(world, style, view, limb, hold_id, pose, supports)
    return Move(limb, hold_id, pose, score)


def _reach_pose(style, view, specs, support_points, limb, target, solve):
    x, y, angle = view.pose
    targets = {**support_points, limb: target}
    tilt = -style.reach_tilt_rad if target[0] >= x else style.reach_tilt_rad
    pose = nearest_feasible_pose(specs, targets, (x, y + style.reach_lift_m, tilt), radius=0.45, step=0.075, solve=solve)
    if pose is None and view.has_caught:  # after a catch the body hangs awkwardly: also try a few plain tilts
        for torso_angle in dict.fromkeys((angle, 0.0, -0.3, 0.3)):
            pose = nearest_feasible_pose(specs, targets, (x, y, torso_angle), radius=0.2, step=0.04, solve=solve)
            if pose is not None:
                break
    return pose


def can_reach_from(view, limb, supports):
    contacts = view.contacts if view.has_caught else view.placed
    bearing = [other for other in supports if contacts[other] is not None]
    if view.has_caught and view.placed[limb] is None:
        return any(is_hand(other) for other in bearing)
    return keeps_enough_support(bearing)


def reaches(world, style, view, solve):
    for limb, spec in enumerate(world.specs):
        supports = supports_for(view, limb)
        if not can_reach_from(view, limb, supports):
            continue
        anchors = {other: view.anchors[other] for other in supports}
        root = limb_root(view.pose, spec)
        for hold in available_holds(world, view, limb):
            target = contact_point(hold, limb, world.foot_radius_m)
            if math.dist(root, target) > spec.reach + REACH_SLACK_M:
                continue
            pose = _reach_pose(style, view, world.specs, anchors, limb, target, solve)
            if pose is not None:
                yield _option(world, style, view, limb, hold.id, pose, supports)


def jumps(world, style, view, reachable):
    if style.jump_willingness <= 0:
        return
    anchors = held_points(view)
    for hand in (0, 1):
        supports = supports_for(view, hand)
        if not jump.can_launch(hand, supports):
            continue
        for hold in available_holds(world, view, hand):
            if (hand, hold.id) in reachable:
                continue
            move = jump.to_hold(world, style, view, hand, hold, anchors, supports)
            if move is not None:
                yield move


def reposition_move(world, style, view, solve):
    """Shift the torso a step toward the goal keeping every hold, if three or more limbs are on."""
    held = held_points(view)
    if len(held) < 3:
        return None
    x, y, angle = view.pose
    goal_x, goal_y = view.goal
    distance = math.dist((x, y), (goal_x, goal_y)) or 1.0
    prefer = (x + REPOSITION_STEP_M * (goal_x - x) / distance, y + REPOSITION_STEP_M * (goal_y - y) / distance, angle)
    pose = nearest_feasible_pose(world.specs, held, prefer, radius=0.2, step=0.05, solve=solve)
    if pose is None or math.dist(pose[:2], (x, y)) <= MIN_REPOSITION_M:
        return None
    return _option(world, style, view, None, None, pose, {})


def prefer_unlocking(world, style, view, ranked, solve):
    """Move to the front the first of the top foot moves after which a hand could reach a higher hold."""
    holds = world.route.holds
    highest = max((holds[hold_id].y for hold_id in view.placed[:2] if hold_id is not None),
                  default=view.pose[1])
    for option in ranked[:LOOKAHEAD_MOVES]:
        if option.limb is None or is_hand(option.limb):
            continue
        placed, anchors = list(view.placed), list(view.anchors)
        placed[option.limb] = option.hold
        anchors[option.limb] = limb_target(world, option.limb, option.hold)
        after = replace(view, pose=option.pose, placed=placed, contacts=placed, anchors=anchors, tips=anchors)
        if any(is_hand(following.limb) and holds[following.hold].y > highest
               for following in reaches(world, style, after, solve)):
            return [option] + [other for other in ranked if other is not option]
    return ranked


def prepare_pose(world, style, view, move):
    """Before letting go: a pose keeping every hold, shifted toward the staying supports and lowered by the knee bend."""
    held = held_points(view)
    staying = [held[limb] for limb in held if limb != move.limb]
    centre_x = sum(point[0] for point in staying) / len(staying) if staying else view.pose[0]
    reach_x, reach_y, reach_angle = move.pose
    side = 1 if centre_x >= reach_x else -1
    drop = world.leg_length * (1 - math.cos(style.prepare_knee_bend_rad / 2))
    prefer = (reach_x + side * style.prepare_shift_m, reach_y - drop, reach_angle)
    return nearest_feasible_pose(world.specs, held, prefer, radius=0.45, step=0.05) or view.pose
