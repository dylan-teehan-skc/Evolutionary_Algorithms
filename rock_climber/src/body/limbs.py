"""The four limbs: their sizes and joint limits, and the planar two-link geometry of reaching.

Every list of limbs, joints or contacts uses this order: right hand, left hand, right foot, left foot.
A pose is the torso (x, y, angle). Joint angles (q1, q2) are the shoulder or hip and the elbow or knee,
each relative to its parent segment.
"""
import math
from dataclasses import dataclass

from src.numeric import limit_to_range

LIMB_NAMES = ("right_hand", "left_hand", "right_foot", "left_foot")
JOINT_NAMES = ("right_shoulder", "right_elbow", "left_shoulder", "left_elbow",
               "right_hip", "right_knee", "left_hip", "left_knee")
LIMIT_TOLERANCE_RAD = 1e-9


def is_hand(limb):
    """True for the two hands."""
    return limb < 2


def is_right(limb):
    """True for the right hand and the right foot."""
    return limb % 2 == 0


def partner(limb):
    """The same limb on the other side: right hand <-> left hand, right foot <-> left foot."""
    return limb ^ 1


@dataclass(frozen=True, slots=True)
class LimbSpec:
    """One arm or leg. Upper is the upper arm or thigh, lower the forearm or shin, root the shoulder or hip.

    rest_angle points a straight limb at zero joint angles (arms up, legs down); joint_limits are (low, high)
    for the root joint then the elbow or knee; tip_limits bound the lower segment's angle to the torso;
    reach is the furthest the tip is ever asked to go from the root."""
    name: str
    root_offset: tuple
    upper_length: float
    lower_length: float
    rest_angle: float
    joint_limits: tuple
    tip_limits: tuple
    reach: float


def limb_specs(body, joint_limits):
    """One LimbSpec per limb, from the `body_proportions` and `joint_limits_rad` sections of config.yaml."""
    half_torso = body["torso"]["length_m"] / 2
    specs = []
    for limb, name in enumerate(LIMB_NAMES):
        side = 1 if is_right(limb) else -1
        arm = is_hand(limb)
        upper = body["upper_arm" if arm else "thigh"]["length_m"]
        lower = body["forearm" if arm else "shin"]["length_m"]
        specs.append(LimbSpec(
            name=name,
            root_offset=(side * body["shoulder_offset_m" if arm else "hip_offset_m"], half_torso if arm else -half_torso),
            upper_length=upper,
            lower_length=lower,
            rest_angle=math.pi / 2 if arm else -math.pi / 2,
            joint_limits=(tuple(joint_limits[JOINT_NAMES[2 * limb]]), tuple(joint_limits[JOINT_NAMES[2 * limb + 1]])),
            tip_limits=tuple(joint_limits[f"{name.split('_')[0]}_{'forearm' if arm else 'shin'}"]),
            reach=body["reach_fraction"] * (upper + lower),
        ))
    return specs


def wrap_angle(angle):
    """`angle` wrapped into [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def local_to_world(pose, point):
    """A point given in torso coordinates, in world coordinates."""
    x, y, angle = pose
    cos, sin = math.cos(angle), math.sin(angle)
    return x + cos * point[0] - sin * point[1], y + sin * point[0] + cos * point[1]


def limb_root(pose, spec):
    """World position of the limb's shoulder or hip."""
    return local_to_world(pose, spec.root_offset)


def limb_points(pose, spec, q1, q2):
    """World positions of the (elbow or knee, tip) for these joint angles."""
    root_x, root_y = limb_root(pose, spec)
    a1 = spec.rest_angle + pose[2] + q1
    a2 = a1 + q2
    mid_x, mid_y = root_x + spec.upper_length * math.cos(a1), root_y + spec.upper_length * math.sin(a1)
    return (mid_x, mid_y), (mid_x + spec.lower_length * math.cos(a2), mid_y + spec.lower_length * math.sin(a2))


def within_joint_limits(angles, spec):
    """True if both joint angles, and the forearm or shin angle they make, are inside the limb's limits."""
    inside = all(low - LIMIT_TOLERANCE_RAD <= angle <= high + LIMIT_TOLERANCE_RAD
                 for angle, (low, high) in zip(angles, spec.joint_limits))
    if inside and spec.tip_limits:
        low, high = spec.tip_limits
        inside = low - LIMIT_TOLERANCE_RAD <= angles[0] + angles[1] <= high + LIMIT_TOLERANCE_RAD
    return inside


def solve_joint_angles(pose, spec, target, prefer=None):
    """Joint angles that put the tip on `target` within the limits and reach, else None.

    Of the two elbow/knee branches, returns the one nearest `prefer`."""
    root_x, root_y = limb_root(pose, spec)
    to_x, to_y = target[0] - root_x, target[1] - root_y
    distance = math.hypot(to_x, to_y)
    l1, l2 = spec.upper_length, spec.lower_length
    if distance > spec.reach + 1e-12 or distance < abs(l1 - l2) + 1e-9:
        return None
    cos_q2 = limit_to_range((distance * distance - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0)
    found = []
    for q2 in (math.acos(cos_q2), -math.acos(cos_q2)):
        a1 = math.atan2(to_y, to_x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
        angles = (wrap_angle(a1 - spec.rest_angle - pose[2]), q2)
        if within_joint_limits(angles, spec):
            found.append(angles)
    if not found:
        return None
    reference = prefer or (0.0, 0.0)
    return min(found, key=lambda angles: abs(wrap_angle(angles[0] - reference[0])) + abs(angles[1] - reference[1]))


def solve_joint_angles_toward(pose, spec, target, prefer=None):
    """Like solve_joint_angles, but an out-of-reach target is replaced by the nearest reachable point toward it."""
    angles = solve_joint_angles(pose, spec, target, prefer)
    if angles is not None:
        return angles
    root = limb_root(pose, spec)
    distance = math.dist(root, target) or 1.0
    scale = 0.95 * spec.reach / distance
    return solve_joint_angles(pose, spec, (root[0] + scale * (target[0] - root[0]), root[1] + scale * (target[1] - root[1])),
                              prefer)
