import math

# limb index order used everywhere: hands then feet, right before left
LIMBS = ("right_hand", "left_hand", "right_foot", "left_foot")
JOINTS = ("right_shoulder", "right_elbow", "left_shoulder", "left_elbow",
          "right_hip", "right_knee", "left_hip", "left_knee")


def limbs(body):
    # one spec per limb: torso-local root, link lengths, rest direction (arms up, legs down), limits
    t = body["torso"]["length"] / 2
    out = []
    for i, name in enumerate(LIMBS):
        side = 1 if i % 2 == 0 else -1
        arm = i < 2
        l1 = body["upper_arm" if arm else "thigh"]["length"]
        l2 = body["forearm" if arm else "shin"]["length"]
        out.append({
            "name": name,
            "root": (side * body["shoulder_half_width" if arm else "hip_half_width"], t if arm else -t),
            "l1": l1, "l2": l2,
            "rest": math.pi / 2 if arm else -math.pi / 2,
            "limits": (tuple(body["limits"][JOINTS[2 * i]]), tuple(body["limits"][JOINTS[2 * i + 1]])),
            # far segment's angle relative to the torso: anatomy the two joint limits alone can't express
            "tip_limits": tuple(body["limits"][f"{name.split('_')[0]}_{'forearm' if arm else 'shin'}"]),
            "reach": body["reach_margin"] * (l1 + l2),
        })
    return out


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def local_to_world(pose, p):
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]


def root(pose, spec):
    return local_to_world(pose, spec["root"])


def fk(pose, spec, q1, q2):
    # (elbow or knee, tip) in world coordinates
    rx, ry = root(pose, spec)
    a1 = spec["rest"] + pose[2] + q1
    a2 = a1 + q2
    mx, my = rx + spec["l1"] * math.cos(a1), ry + spec["l1"] * math.sin(a1)
    return (mx, my), (mx + spec["l2"] * math.cos(a2), my + spec["l2"] * math.sin(a2))


def legal(q, spec):
    ok = all(lo - 1e-9 <= a <= hi + 1e-9 for a, (lo, hi) in zip(q, spec["limits"]))
    if ok and spec["tip_limits"]:
        lo, hi = spec["tip_limits"]
        ok = lo - 1e-9 <= q[0] + q[1] <= hi + 1e-9
    return ok


def ik(pose, spec, target, prefer=None):
    # (q1, q2) putting the tip on target inside the joint limits and reach margin, else None;
    # of the two branches, the one nearest `prefer`
    rx, ry = root(pose, spec)
    vx, vy = target[0] - rx, target[1] - ry
    d = math.hypot(vx, vy)
    l1, l2 = spec["l1"], spec["l2"]
    if d > spec["reach"] + 1e-12 or d < abs(l1 - l2) + 1e-9:
        return None
    c2 = max(-1.0, min(1.0, (d * d - l1 * l1 - l2 * l2) / (2 * l1 * l2)))
    found = []
    for q2 in (math.acos(c2), -math.acos(c2)):
        a1 = math.atan2(vy, vx) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
        q = (wrap(a1 - spec["rest"] - pose[2]), q2)
        if legal(q, spec):
            found.append(q)
    if not found:
        return None
    ref = prefer or (0.0, 0.0)
    return min(found, key=lambda q: abs(wrap(q[0] - ref[0])) + abs(q[1] - ref[1]))


def ik_toward(pose, spec, target, prefer=None):
    # like ik, but an out-of-reach target is replaced by the nearest reachable point on the way to it
    q = ik(pose, spec, target, prefer)
    if q is not None:
        return q
    r = root(pose, spec)
    d = math.dist(r, target) or 1.0
    k = 0.95 * spec["reach"] / d
    return ik(pose, spec, (r[0] + k * (target[0] - r[0]), r[1] + k * (target[1] - r[1])), prefer)
