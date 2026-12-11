
"""Rank candidate climbing moves using the weights from the climber's genome."""

import math

from src.body.contacts import contact_point, hand_point
from src.body.limbs import is_hand, is_right, limb_root, partner
from src.numeric import limit_to_range


HANDS = (0, 1)
PROGRESS_SCALE_M = 0.3
FUTURE_HOLDS_FOR_FULL_SCORE = 4


def move_score(world, style, view, limb, hold_id, pose, supports):
    """Score a candidate move using progress, stability and genome preferences."""
    progress = _progress_score(view, pose, style)

    if limb is None:
        return progress

    hold = world.route.holds[hold_id]
    spec = world.specs[limb]
    target = contact_point(hold, limb, world.foot_radius_m)

    score = progress
    score += _reach_score(view, limb, target, spec, style)
    score += _strength_score(world, hold, supports, style)
    score += _future_score(world, view, pose, supports, hold_id, style)
    score += _movement_score(world, view, pose, limb, target, supports, style)

    return score


def _progress_score(view, pose, style):
    """Reward moves that bring the torso closer to the goal."""
    current_distance = math.dist(view.pose[:2], view.goal)
    new_distance = math.dist(pose[:2], view.goal)

    progress = limit_to_range(
        (current_distance - new_distance) / PROGRESS_SCALE_M,
        -1.0,
        1.0,
    )
    return style.progress_weight * progress


def _reach_score(view, limb, target, spec, style):
    """Penalise moves that require a limb to reach a distant hold."""
    limb_length = spec.upper_length + spec.lower_length
    distance = min(1.5, math.dist(view.tips[limb], target) / limb_length)

    return -style.reach_distance_penalty * distance


def _strength_score(world, hold, supports, style):
    """Reward strong holds and sufficient support from existing contacts."""
    hold_strength = min(1.0, hold.capacity / (5 * world.weight))

    total_support = sum(
        world.route.holds[held].capacity
        for held in supports.values()
    )
    support_strength = min(1.0, total_support / (10 * world.weight))

    return (
        style.hold_strength_weight * hold_strength
        + style.support_strength_weight * support_strength
    )


def _future_score(world, view, pose, supports, hold_id, style):
    """Reward positions with more reachable holds above the hands."""
    occupied = set(supports.values()) | {hold_id}
    future_holds = _future_holds(world, view, pose, occupied)

    return style.next_holds_weight * future_holds


def _future_holds(world, view, pose, occupied):
    """Count reachable, unoccupied holds above both hands."""
    highest_hand = max(view.tips[0][1], view.tips[1][1])

    available_holds = [
        hold
        for hold in world.route.holds.values()
        if hold.id not in occupied
        and hold.y > highest_hand
        and _a_hand_reaches(world.specs, pose, hold)
    ]

    return min(1.0, len(available_holds) / FUTURE_HOLDS_FOR_FULL_SCORE)


def _a_hand_reaches(specs, pose, hold):
    """Check whether either hand can reach a hold from the given pose."""
    return any(
        math.dist(limb_root(pose, specs[hand]), hand_point(hold))
        <= specs[hand].reach
        for hand in HANDS
    )


def _movement_score(world, view, pose, limb, target, supports, style):
    """Score movement preferences encoded in the genome."""
    score = _limb_preference_score(limb, style)
    score += _revisit_score(view, limb, style)
    score += _hold_size_score(world.route.holds, target, style)
    score -= style.crossing_penalty * _crosses_partner(view, limb, target, supports)
    score += style.straight_arm_bonus * _support_arm_extension(
        world, view, pose, supports
    )
    score += style.unloaded_limb_bonus * (
        1 - min(1.0, view.loads[limb] / world.weight)
    )
    score += 0.5 * style.right_side_bias * (
        1 if is_right(limb) else -1
    )

    return score


def _limb_preference_score(limb, style):
    """Apply the genome's preference for moving hands or feet."""
    return style.hand_move_bonus if is_hand(limb) else style.foot_move_bonus


def _revisit_score(view, limb, style):
    """Penalise repeatedly visiting the same hold with the same limb."""
    visits = view.visits.get((limb, view.targets[limb]), 0) if hasattr(view, "targets") else 0
    revisit = min(style.revisit_penalty_cap, visits / 2)

    return -style.revisit_penalty * revisit


def _hold_size_score(holds, target, style):
    """Reward larger holds."""
    hold = next(hold for hold in holds.values() if hold.id == target)
    size = limit_to_range((hold.radius - 0.03) / 0.04, 0.0, 1.0)

    return style.big_hold_weight * size


def _crosses_partner(view, limb, target, supports):
    """Check whether a limb would cross over its supporting partner."""
    other = partner(limb)

    if other not in supports:
        return False

    other_x = view.anchors[other][0]
    return target[0] < other_x if is_right(limb) else target[0] > other_x


def _support_arm_extension(world, view, pose, supports):
    """Measure how straight the supporting arms are."""
    specs = world.specs
    supporting_hands = [limb for limb in supports if is_hand(limb)]

    if not supporting_hands:
        return 0.0

    extensions = [
        min(
            1.0,
            math.dist(limb_root(pose, specs[hand]), view.anchors[hand])
            / specs[hand].reach,
        )
        for hand in supporting_hands
    ]

    return sum(extensions) / len(extensions)
