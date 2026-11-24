import math
from functools import lru_cache

from src.body.contacts import foot_point, hand_point
from src.body.kinematics import ik


def angles_for(specs, targets, pose, prefer=None):
    # {limb: (q1, q2)} reaching every target from this torso pose, or None if any limb cannot
    out = {}
    for i, p in targets.items():
        q = ik(pose, specs[i], p, prefer and prefer.get(i))
        if q is None:
            return None
        out[i] = q
    return out


def _grid(centre, radius, step):
    return _sorted_grid(float(centre[0]), float(centre[1]), radius, step)


@lru_cache(maxsize=4096)  # pure: the planner asks for the same grid for every limb and hold it scores in one decision
def _sorted_grid(cx, cy, radius, step):
    centre = (cx, cy)
    n = int(round(radius / step))
    cells = [(centre[0] + i * step, centre[1] + j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)]
    return tuple(sorted(cells, key=lambda c: (math.dist(c, centre), c)))  # nearest first, deterministic ties


def search(specs, targets, prefer, radius=0.4, step=0.05, *, solve=None):
    # the feasible torso pose nearest `prefer` (x, y, angle; angle held fixed), else None
    if solve is None:
        solve = lambda pose, limb, target: ik(pose, specs[limb], target)
    for x, y in _grid(prefer, radius, step):
        pose = (x, y, prefer[2])
        if all(solve(pose, limb, point) is not None for limb, point in targets.items()):
            return pose
    return None


def targets(route, holds_by_limb, foot_radius):
    # {limb: point} where each limb's tip sits on its hold: hands on the hold, feet resting on its ledge
    return {i: hand_point(route["holds"][h]) if i < 2 else foot_point(route["holds"][h], foot_radius)
            for i, h in holds_by_limb.items() if h is not None}


def start_pose(specs, route, foot_radius):
    # torso placed over the start holds, between hands and feet
    pts = targets(route, dict(enumerate(route["start"])), foot_radius)
    cx = sum(p[0] for p in pts.values()) / 4
    cy = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4
    return search(specs, pts, (cx, cy, 0.0), radius=0.6)
