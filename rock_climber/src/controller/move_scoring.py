"""Scoring a candidate move: the features that describe it, and how much a climbing style likes them.

Every feature is roughly in [0, 1] (progress in [-1, 1]); the style's genes weight them into one score.
"""
import math

from src.body.contacts import contact_point, hand_point
from src.body.limbs import is_hand, is_right, limb_root, partner
from src.numeric import limit_to_range

HANDS = (0, 1)
PROGRESS_SCALE_M = 0.3  # a move bringing the torso this much closer to the goal scores full progress
MAX_REACH_DISTANCE = 1.5  # reach distance, in limb lengths, beyond which a move is no worse
HOLD_CAPACITY_SCALE = 5  # in body weights: a hold this strong scores full capacity
SUPPORT_CAPACITY_SCALE = 10  # in body weights, summed over the staying holds
FUTURE_HOLDS_FOR_FULL_SCORE = 4
SMALL_HOLD_M, HOLD_SIZE_RANGE_M = 0.03, 0.04  # radius scoring 0, and the extra radius scoring 1
TORSO_ONLY_FEATURES = {"distance": 0.0, "capacity": 0.0, "support": 0.0, "future": 0.0, "revisit": 0.0,
                       "hold_size": 0.0, "crossing": 0.0, "extension": 0.0}


def limb_target(world, limb, hold_id):
    """Where the limb's tip sits on the hold."""
    return contact_point(world["route"].holds[hold_id], limb, world["foot_radius_m"])


def move_features(world, style, view, limb, hold_id, pose, supports):
    """The features a move is scored on. limb None means a torso-only move; `supports` maps each staying limb to its
    hold; `pose` is the torso pose the move ends in."""
    features = {"progress": _progress(view, pose)}
    if limb is None:
        return features | TORSO_ONLY_FEATURES
    hold, target = world["route"].holds[hold_id], limb_target(world, limb, hold_id)
    return features | {
        "distance": _reach_distance(world, view, limb, target),
        "capacity": min(1.0, hold.capacity / (HOLD_CAPACITY_SCALE * world["weight"])),
        "support": _support_capacity(world, supports),
        "future": _future_holds(world, view, pose, occupied=set(supports.values()) | {hold_id}),
        "revisit": min(style.revisit_penalty_cap, view.visits.get((limb, hold_id), 0) / 2),
        "hold_size": limit_to_range((hold.radius - SMALL_HOLD_M) / HOLD_SIZE_RANGE_M, 0.0, 1.0),
        "crossing": 1.0 if _crosses_partner(view, limb, target, supports) else 0.0,
        "extension": _support_arm_extension(world, view, pose, supports),
    }


def move_score(style, view, limb, features, weight):
    """How much the climbing style likes a move with these features."""
    score = _route_score(style, features) + _stance_score(style, features)
    if limb is None:
        return score
    limb_kind_bonus = style.hand_move_bonus if is_hand(limb) else style.foot_move_bonus
    unloaded_bonus = style.unloaded_limb_bonus * (1 - min(1.0, view.loads[limb] / weight))
    side_bias = 0.5 * style.right_side_bias * (1 if is_right(limb) else -1)
    return score + limb_kind_bonus + unloaded_bonus + side_bias


def _route_score(style, features):
    """The six MOVE_WEIGHTS genes: progress, reach, hold strengths, holds ahead and revisits."""
    return (style.progress_weight * features["progress"]
            - style.reach_distance_penalty * features["distance"]
            + style.hold_strength_weight * features["capacity"]
            + style.support_strength_weight * features["support"]
            + style.next_holds_weight * features["future"]
            - style.revisit_penalty * features["revisit"])


def _stance_score(style, features):
    """The MOVE_PREFERENCES genes: hold size, crossing over, straight arms."""
    return (style.big_hold_weight * features["hold_size"]
            - style.crossing_penalty * features["crossing"]
            + style.straight_arm_bonus * features["extension"])


def _progress(view, pose):
    """How much closer the torso ends to the goal, scaled to [-1, 1]."""
    before, after = math.dist(view.pose[:2], view.goal), math.dist(pose[:2], view.goal)
    return limit_to_range((before - after) / PROGRESS_SCALE_M, -1.0, 1.0)


def _reach_distance(world, view, limb, target):
    """How far the limb's tip has to travel, in limb lengths."""
    spec = world["specs"][limb]
    return min(MAX_REACH_DISTANCE, math.dist(view.tips[limb], target) / (spec.upper_length + spec.lower_length))


def _support_capacity(world, supports):
    """The combined strength of the holds the other limbs stay on."""
    holds = world["route"].holds
    total = sum(holds[hold_id].capacity for hold_id in supports.values())
    return min(1.0, total / (SUPPORT_CAPACITY_SCALE * world["weight"]))


def _future_holds(world, view, pose, occupied):
    """How many free holds above both hands a hand could reach from `pose`, as a share of a full score."""
    top_hand_y = max(view.tips[0][1], view.tips[1][1])
    ahead = [hold for hold in world["route"].holds.values()
             if hold.id not in occupied and hold.y > top_hand_y and _a_hand_reaches(world["specs"], pose, hold)]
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
    specs = world["specs"]
    hands = [limb for limb in supports if is_hand(limb)]
    if not hands:
        return 0.0
    stretch = [min(1.0, math.dist(limb_root(pose, specs[hand]), view.anchors[hand]) / specs[hand].reach)
               for hand in hands]
    return sum(stretch) / len(hands)
