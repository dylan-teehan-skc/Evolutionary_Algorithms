"""Planar two-link limb geometry: joint angles -> points, and target point -> joint angles.

A pose is the torso (x, y, angle). Joint angles (q1, q2) are the shoulder or hip and the elbow or knee,
each relative to its parent segment.
"""
import math
from src.numeric import clamp


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def local_to_world(pose, point):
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


def within_joint_limits(q, spec):
    inside = all(low - 1e-9 <= angle <= high + 1e-9 for angle, (low, high) in zip(q, spec.joint_limits))
    if inside and spec.tip_limits:
        low, high = spec.tip_limits
        inside = low - 1e-9 <= q[0] + q[1] <= high + 1e-9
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
    cos_q2 = clamp((distance * distance - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1.0, 1.0)
    found = []
    for q2 in (math.acos(cos_q2), -math.acos(cos_q2)):
        a1 = math.atan2(to_y, to_x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
        q = (wrap_angle(a1 - spec.rest_angle - pose[2]), q2)
        if within_joint_limits(q, spec):
            found.append(q)
    if not found:
        return None
    reference = prefer or (0.0, 0.0)
    return min(found, key=lambda q: abs(wrap_angle(q[0] - reference[0])) + abs(q[1] - reference[1]))


def solve_joint_angles_toward(pose, spec, target, prefer=None):
    """Like solve_joint_angles, but an out-of-reach target is replaced by the nearest reachable point toward it."""
    q = solve_joint_angles(pose, spec, target, prefer)
    if q is not None:
        return q
    root = limb_root(pose, spec)
    distance = math.dist(root, target) or 1.0
    scale = 0.95 * spec.reach / distance
    return solve_joint_angles(pose, spec, (root[0] + scale * (target[0] - root[0]), root[1] + scale * (target[1] - root[1])),
                              prefer)
