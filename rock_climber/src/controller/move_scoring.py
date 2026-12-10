"""Rank a candidate move using the weights from the climber's genome."""
import math

from src.body.contacts import contact_point, hand_point
from src.body.limbs import is_hand, is_right, limb_root, partner
from src.numeric import limit_to_range

HANDS = (0, 1)
PROGRESS_SCALE_M = 0.3
FUTURE_HOLDS_FOR_FULL_SCORE = 4


def move_score(world, style, view, limb, hold_id, pose, supports):
    """Score progress, reach, support and the preferences encoded by the genome."""
    holds, specs = world.route.holds, world.specs
    before, after = math.dist(view.pose[:2], view.goal), math.dist(pose[:2], view.goal)
    progress = limit_to_range((before - after) / PROGRESS_SCALE_M, -1.0, 1.0)
    if limb is None:
        return style.progress_weight * progress
    spec, hold, target = specs[limb], holds[hold_id], contact_point(holds[hold_id], limb, world.foot_radius_m)
    distance = min(1.5, math.dist(view.tips[limb], target) / (spec.upper_length + spec.lower_length))
    capacity = min(1.0, hold.capacity / (5 * world.weight))
    support = min(1.0, sum(holds[held].capacity for held in supports.values()) / (10 * world.weight))
    future = _future_holds(world, view, pose, occupied=set(supports.values()) | {hold_id})
    revisit = min(style.revisit_penalty_cap, view.visits.get((limb, hold_id), 0) / 2)
    hold_size = limit_to_range((hold.radius - 0.03) / 0.04, 0.0, 1.0)
    crosses = _crosses_partner(view, limb, target, supports)
    extension = _support_arm_extension(world, view, pose, supports)
    score = (style.progress_weight * progress - style.reach_distance_penalty * distance
             + style.hold_strength_weight * capacity + style.support_strength_weight * support
             + style.next_holds_weight * future - style.revisit_penalty * revisit)
    score += (style.big_hold_weight * hold_size - style.crossing_penalty * crosses
              + style.straight_arm_bonus * extension)
    score += style.hand_move_bonus if is_hand(limb) else style.foot_move_bonus
    score += style.unloaded_limb_bonus * (1 - min(1.0, view.loads[limb] / world.weight))
    score += 0.5 * style.right_side_bias * (1 if is_right(limb) else -1)
    return score


def _future_holds(world, view, pose, occupied):
    """How many free holds above both hands a hand could reach from `pose`, as a share of a full score."""
    top_hand_y = max(view.tips[0][1], view.tips[1][1])
    ahead = [hold for hold in world.route.holds.values()
             if hold.id not in occupied and hold.y > top_hand_y and _a_hand_reaches(world.specs, pose, hold)]
    return min(1.0, len(ahead) / FUTURE_HOLDS_FOR_FULL_SCORE)


def _a_hand_reaches(specs, pose, hold):
    return any(math.dist(limb_root(pose, specs[hand]), hand_point(hold)) <= specs[hand].reach for hand in HANDS)


def _crosses_partner(view, limb, target, supports):
    """True if the limb would cross over its partner (the other hand, or the other foot) on its hold."""
    other = partner(limb)
    if other not in supports:
        return False
    other_x = view.anchors[other][0]
    return target[0] < other_x if is_right(limb) else target[0] > other_x


def _support_arm_extension(world, view, pose, supports):
    """How straight the supporting arms hang from `pose`, on average: 1 is fully stretched, 0 for no arms."""
    specs = world.specs
    hands = [limb for limb in supports if is_hand(limb)]
    if not hands:
        return 0.0
    stretch = [min(1.0, math.dist(limb_root(pose, specs[hand]), view.anchors[hand]) / specs[hand].reach)
               for hand in hands]
    return sum(stretch) / len(hands)
