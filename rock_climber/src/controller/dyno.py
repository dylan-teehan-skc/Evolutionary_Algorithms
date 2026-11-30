import math
from dataclasses import replace

from src.body.contacts import hand_point
from src.body.kinematics import limb_root
from src.body.pose_search import search
from src.numeric import clamp

# The dyno (added in V3): crouch, drive the legs up, release the reaching hand, catch near the top of the motion.
# No launch impulse: only the motors. jump_willingness = 0 (the default) turns it off.

RISE = 0.45  # m beyond its launch pose a dyno may get the torso: only for choosing what to try; physics decides
DRIVE = 0.6  # m above launch the leg drive aims, past where it must get, so the body still carries momentum at the catch
# measured (Gate E, tests/test_physics_gates.py): from the start stance a dyno catches holds ~0.3 m past static reach
COST = 1.0  # score handicap of a dyno at the lowest trigger, falling to 0 at trigger 1
DRIVE_SPEED = 1.5  # m/s torso setpoint speed of a full-speed leg drive (jump_leg_speed = 1)
LAUNCH_SHIFT = 0.2  # m, furthest the launch pose moves sideways toward the target
LAUNCH_UP = 0.4  # m above the current torso the launch-pose search starts
PHASES = ("crouch", "drive")


def candidates(world, style, view, attached, static, features, score):
    # hand holds out of static reach that a leg drive could bring within reach; `static` = pairs already offered
    if style.jump_willingness <= 0:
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
            dx = clamp(target[0] - x, -LAUNCH_SHIFT, LAUNCH_SHIFT)
            # launch from the highest stance that keeps all four contacts (nearest-first search from above)
            launch = search(specs, everyone, (x + dx, y + LAUNCH_UP, th), radius=LAUNCH_UP, step=0.05)
            if launch is None:
                continue
            top = (launch[0], launch[1] + RISE, launch[2])
            if math.dist(limb_root(top, specs[hand]), target) > specs[hand].reach:
                continue
            f = features(hand, hid, top, supports)
            aim = (launch[0], launch[1] + DRIVE, launch[2])
            out.append({"limb": hand, "hold": hid, "pose": aim, "launch": launch, "dyno": True,
                        "score": score(hand, f) - COST * (1 - style.jump_willingness), "features": f})
    return out


def crouch_pose(world, style, view, move):
    # all four contacts kept, torso lowered by the evolved crouch below the launch pose
    lx, ly, lth = move["launch"]
    pts = {i: view["anchors"][i] for i, h in enumerate(view["placed"]) if h is not None}
    return search(world["specs"], pts, (lx, ly - style.jump_crouch_m, lth), radius=0.15, step=0.03) or move["launch"]


def drive_speed(style):
    return DRIVE_SPEED * style.jump_leg_speed


def final_jump_params(style):
    return replace(style, jump_crouch_m=clamp(style.jump_crouch_m + style.final_jump_crouch_offset_m, 0.0, 0.15),
                jump_leg_speed=clamp(style.jump_leg_speed + style.final_jump_leg_speed_offset, 0.3, 1.0),
                jump_release_delay_seconds=clamp(style.jump_release_delay_seconds + style.final_jump_release_offset_seconds, 0.0, 0.3))


def moving(state):
    # the reaching hand is a free limb only once it has let go
    return state["move"]["limb"] if state["phase"] == "drive" and state.get("released") is not None else None


def step(style, state, obs):
    # advance a dyno one tick: returns (state changes, command additions, outcome) with outcome
    # "drive" (crouch over), "caught", "missed" or None
    t, move = obs["t"], state["move"]
    hand, elapsed = move["limb"], t - state["since"]
    if state["phase"] == "crouch":
        return {}, {}, "drive" if elapsed >= style.prepare_seconds else None
    released = state.get("released")
    if released is None:
        if elapsed >= style.jump_release_delay_seconds:
            return {"released": t}, {"release": [hand]}, None
        return {}, {}, None
    if obs["placed"][hand] == move["hold"]:
        return {}, {}, "caught"
    if t - released >= style.reach_timeout_seconds:
        return {}, {}, "missed"
    return {}, {"grip": [(hand, move["hold"])]}, None
