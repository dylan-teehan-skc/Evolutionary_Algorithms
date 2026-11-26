import math

from src.body.contacts import hand_point
from src.body.kinematics import root
from src.body.stance import search

# The dyno (added in V3): crouch, drive the legs up, release the reaching hand, catch near the top of the motion.
# No launch impulse: only the motors. dyno_trigger = 0 (the default) turns it off.

RISE = 0.45  # m beyond its launch pose a dyno may get the torso: only for choosing what to try; physics decides
DRIVE = 0.6  # m above launch the leg drive aims, past where it must get, so the body still carries momentum at the catch
# measured (Gate E, tests/test_physics_gates.py): from the start stance a dyno catches holds ~0.3 m past static reach
COST = 1.0  # score handicap of a dyno at the lowest trigger, falling to 0 at trigger 1
DRIVE_SPEED = 1.5  # m/s torso setpoint speed of a full-speed leg drive (leg_speed = 1)
LAUNCH_SHIFT = 0.2  # m, furthest the launch pose moves sideways toward the target
LAUNCH_UP = 0.4  # m above the current torso the launch-pose search starts
PHASES = ("crouch", "drive")


def candidates(world, p, view, attached, static, features, score):
    # hand holds out of static reach that a leg drive could bring within reach; `static` = pairs already offered
    if p["dyno_trigger"] <= 0:
        return []
    specs, holds = world["specs"], world["route"]["holds"]
    occupied = set(attached.values())
    everyone = {i: view["anchors"][i] for i in attached}
    x, y, th = view["pose"]
    out = []
    for hand in (0, 1):
        supports = {i: h for i, h in attached.items() if i != hand}
        if (hand ^ 1) not in supports or not any(i >= 2 for i in supports):
            continue  # the other hand stays on, and at least one foot drives
        for hid in sorted(holds):
            if hand not in attached and hid != view.get("finish"):
                continue
            if hid in occupied or (hand, hid) in static or view["blocked"].get((hand, hid), -1) > view["t"]:
                continue
            if holds[hid]["kind"] == "foot":
                continue
            target = hand_point(holds[hid])
            hand_pos = view["anchors"][hand] if hand in attached else view["tips"][hand]
            if target[1] <= hand_pos[1]:
                continue  # dynos go up
            dx = max(-LAUNCH_SHIFT, min(LAUNCH_SHIFT, target[0] - x))
            # launch from the highest stance that keeps all four contacts (nearest-first search from above)
            launch = search(specs, everyone, (x + dx, y + LAUNCH_UP, th), radius=LAUNCH_UP, step=0.05)
            if launch is None:
                continue
            top = (launch[0], launch[1] + RISE, launch[2])
            if math.dist(root(top, specs[hand]), target) > specs[hand]["reach"]:
                continue
            f = features(hand, hid, top, supports)
            aim = (launch[0], launch[1] + DRIVE, launch[2])
            out.append({"limb": hand, "hold": hid, "pose": aim, "launch": launch, "dyno": True,
                        "score": score(hand, f) - COST * (1 - p["dyno_trigger"]), "features": f})
    return out


def crouch_pose(world, p, view, move):
    # all four contacts kept, torso lowered by the evolved crouch below the launch pose
    lx, ly, lth = move["launch"]
    pts = {i: view["anchors"][i] for i, h in enumerate(view["placed"]) if h is not None}
    return search(world["specs"], pts, (lx, ly - p["crouch_amp"], lth), radius=0.15, step=0.03) or move["launch"]


def drive_speed(p):
    return DRIVE_SPEED * p["leg_speed"]


def final_jump_params(p):
    return dict(p, crouch_amp=max(0.0, min(0.15, p["crouch_amp"] + p["final_crouch_offset"])),
                leg_speed=max(0.3, min(1.0, p["leg_speed"] + p["final_leg_speed_offset"])),
                release_delay=max(0.0, min(0.3, p["release_delay"] + p["final_release_offset"])))


def moving(state):
    # the reaching hand is a free limb only once it has let go
    return state["move"]["limb"] if state["phase"] == "drive" and state.get("released") is not None else None


def step(p, state, obs):
    # advance a dyno one tick: returns (state changes, command additions, outcome) with outcome
    # "drive" (crouch over), "caught", "missed" or None
    t, move = obs["t"], state["move"]
    hand, elapsed = move["limb"], t - state["since"]
    if state["phase"] == "crouch":
        return {}, {}, "drive" if elapsed >= p["prep_time"] else None
    released = state.get("released")
    if released is None:
        if elapsed >= p["release_delay"]:
            return {"released": t}, {"release": [hand]}, None
        return {}, {}, None
    if obs["placed"][hand] == move["hold"]:
        return {}, {}, "caught"
    if t - released >= p["reach_time"]:
        return {}, {}, "missed"
    return {}, {"grip": [(hand, move["hold"])]}, None
