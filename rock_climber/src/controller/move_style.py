import math

from src.body.kinematics import limb_root, solve_joint_angles_toward
from src.numeric import clamp

# Move preferences (added in V2): hold size, crossing, straight arms, free-leg free_leg_counterbalance. All off at 0.

FLAG_OUT, FLAG_DROP = 0.45, 0.5  # m: a fully flagged free leg's foot, out from and below its hip
NONE = {"hold_size": 0.0, "crossing": 0.0, "extension": 0.0}  # features of a reposition-only move


def features(world, view, limb, hold, target, pose, supports):
    specs = world["specs"]
    f = {"hold_size": clamp((hold["r"] - 0.03) / 0.04, 0.0, 1.0)}
    partner = limb ^ 1  # right hand <-> left hand, right foot <-> left foot
    if partner in supports:
        px = view["anchors"][partner][0]
        f["crossing"] = 1.0 if (target[0] < px if limb % 2 == 0 else target[0] > px) else 0.0
    else:
        f["crossing"] = 0.0
    hands = [i for i in supports if i < 2]  # how straight the supporting arms hang in the new stance
    f["extension"] = (sum(min(1.0, math.dist(limb_root(pose, specs[i]), view["anchors"][i]) / specs[i].reach)
                          for i in hands) / len(hands)) if hands else 0.0
    return f


def score(style, f):
    # outside V1's normalised weights, so at 0 they leave V1's ranking untouched
    return style.big_hold_weight * f["hold_size"] - style.crossing_penalty * f["crossing"] + style.straight_arm_bonus * f["extension"]


def flag(style, world, obs, sp, hold, q):
    # during a hand reach, each free leg swings out on the side away from the reach to balance the body
    if style.free_leg_counterbalance <= 0:
        return q
    q = list(q)
    away = -1 if hold["x"] >= sp[0] else 1
    for i in (2, 3):
        if obs["placed"][i] is None:
            spec = world["specs"][i]
            hx, hy = limb_root(sp, spec)
            target = (hx + away * FLAG_OUT * style.free_leg_counterbalance, hy - FLAG_DROP)
            got = solve_joint_angles_toward(sp, spec, target, (obs["angles"][2 * i], obs["angles"][2 * i + 1]))
            if got is not None:
                q[2 * i:2 * i + 2] = got
    return q
