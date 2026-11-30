"""Torso pose search: the nearest torso pose from which every limb reaches its target."""
import math
from functools import lru_cache

from src.body.contacts import contact_point
from src.body.limbs import solve_joint_angles


def angles_for(specs, targets, pose, prefer=None):
    """{limb: (q1, q2)} reaching every target from this torso pose, or None if any limb cannot."""
    angles = {}
    for limb, target in targets.items():
        limb_angles = solve_joint_angles(pose, specs[limb], target, prefer and prefer.get(limb))
        if limb_angles is None:
            return None
        angles[limb] = limb_angles
    return angles


def _grid(centre, radius, step):
    return _sorted_grid(float(centre[0]), float(centre[1]), radius, step)


# cached: the planner asks for the same grid for every limb and hold it scores in one decision
@lru_cache(maxsize=4096)
def _sorted_grid(centre_x, centre_y, radius, step):
    """Grid cells nearest the centre first, ties broken by position so the order is deterministic."""
    centre = (centre_x, centre_y)
    cells_each_side = int(round(radius / step))
    cells = [(centre[0] + i * step, centre[1] + j * step)
             for i in range(-cells_each_side, cells_each_side + 1) for j in range(-cells_each_side, cells_each_side + 1)]
    return tuple(sorted(cells, key=lambda cell: (math.dist(cell, centre), cell)))


def nearest_feasible_pose(specs, targets, prefer, radius=0.4, step=0.05, *, solve=None):
    """The feasible torso pose nearest `prefer` (x, y, angle; angle held fixed), else None."""
    if solve is None:
        solve = lambda pose, limb, target: solve_joint_angles(pose, specs[limb], target)
    for x, y in _grid(prefer, radius, step):
        pose = (x, y, prefer[2])
        if all(solve(pose, limb, target) is not None for limb, target in targets.items()):
            return pose
    return None


def contact_targets(route, holds_by_limb, foot_radius):
    """{limb: point} where each limb's tip sits on its hold: hands on the hold, feet resting on its ledge."""
    return {limb: contact_point(route.holds[hold_id], limb, foot_radius)
            for limb, hold_id in holds_by_limb.items() if hold_id is not None}


def start_pose(specs, route, foot_radius):
    """Torso pose over the start holds, centred between hands and feet."""
    points = contact_targets(route, dict(enumerate(route.start)), foot_radius)
    centre_x = sum(x for x, _ in points.values()) / 4
    # chained + on purpose: sum() rounds differently and would move the start pose
    centre_y = (points[0][1] + points[1][1] + points[2][1] + points[3][1]) / 4
    return nearest_feasible_pose(specs, points, (centre_x, centre_y, 0.0), radius=0.6)
