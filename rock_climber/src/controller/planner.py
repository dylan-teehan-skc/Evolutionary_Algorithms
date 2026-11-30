from functools import cache
import math

from src.body.contacts import contact_point, hand_point
from src.body.kinematics import limb_root, solve_joint_angles
from src.body.pose_search import search
from src.controller import dyno, move_style
from src.numeric import clamp

# pure move choice: which limb goes to which hold, and where the torso should be for it

REACH_SLACK = 0.35  # m, a hold this far beyond a limb's reach may still come in range by moving the torso
REPOSITION_STEP = 0.15  # m, how far a reposition-only move shifts the torso toward the goal
PROGRESS_SCALE = 0.3  # m of approach to the goal that scores a full progress point


def point(world, limb, hid):
    return contact_point(world["route"]["holds"][hid], limb, world["foot_radius"])


def supports_ok(supports):
    # minimum support rule: at least one hand and two contacts stay on while a limb moves
    return any(i < 2 for i in supports) and len(supports) >= 2


def _features(world, style, view, limb, hid, pose, supports):
    holds, specs = world["route"]["holds"], world["specs"]
    goal = view["goal"]
    before = math.dist(view["pose"][:2], goal)
    after = math.dist(pose[:2], goal)
    f = {"progress": clamp((before - after) / PROGRESS_SCALE, -1.0, 1.0)}
    if limb is None:  # reposition only
        return dict(f, distance=0.0, capacity=0.0, support=0.0, future=0.0, revisit=0.0, **move_style.NONE)
    spec, hold = specs[limb], holds[hid]
    reach = spec.upper_length + spec.lower_length
    f["distance"] = min(1.5, math.dist(view["tips"][limb], point(world, limb, hid)) / reach)
    f["capacity"] = min(1.0, hold["capacity"] / (5 * world["weight"]))
    f["support"] = min(1.0, sum(holds[h]["capacity"] for h in supports.values()) / (10 * world["weight"]))
    occupied = set(supports.values()) | {hid}
    top = max(view["tips"][0][1], view["tips"][1][1])
    future = 0
    for other in holds.values():  # holds a hand could reach next from the new stance, above both hands now
        if other["id"] in occupied or other["y"] <= top:
            continue
        if any(math.dist(limb_root(pose, specs[h]), hand_point(other)) <= specs[h].reach for h in (0, 1)):
            future += 1
    f["future"] = min(1.0, future / 4)
    # grows by 0.5 per earlier visit, up to revisit_penalty_cap (V3: 1, so 2 visits and 20 looked alike; V4 evolves the cap)
    f["revisit"] = min(style.revisit_penalty_cap, view["visits"].get((limb, hid), 0) / 2)
    f.update(move_style.features(world, view, limb, hold, point(world, limb, hid), pose, supports))
    return f


def _score(style, view, limb, f, weight):
    s = (style.progress_weight * f["progress"] - style.reach_distance_penalty * f["distance"] + style.hold_strength_weight * f["capacity"]
         + style.support_strength_weight * f["support"] + style.next_holds_weight * f["future"] - style.revisit_penalty * f["revisit"])
    s += move_style.score(style, f)
    if limb is None:
        return s
    s += style.hand_move_bonus if limb < 2 else style.foot_move_bonus
    s += style.unloaded_limb_bonus * (1 - min(1.0, view["loads"][limb] / weight))
    s += 0.5 * style.right_side_bias * (1 if limb % 2 == 0 else -1)  # +1 favours right limbs
    return s


def tilt_for(style, pose, target):
    # positive tilt leans the torso's top toward the side the limb is reaching to
    side = 1 if target[0] >= pose[0] else -1
    return -side * style.reach_tilt_rad


def candidates(world, style, view, *, lookahead=True):
    # every legal (limb, hold) move with its reach pose, score and features, best first; plus reposition
    placed = view["placed"]
    attached = {i: h for i, h in enumerate(placed) if h is not None}
    occupied = set(attached.values())
    specs, out = world["specs"], []
    @cache
    def solve(pose, limb, target):
        return solve_joint_angles(pose, specs[limb], target)

    x, y, th = view["pose"]
    after_finish = view.get("after_finish", False)
    live = set(i for i, h in enumerate(view.get("contacts", placed)) if h is not None) if after_finish else set(attached)
    for limb in range(4):
        supports = {i: h for i, h in attached.items() if i != limb}
        live_supports = {i for i in supports if i in live}
        recovering = after_finish and limb not in attached and any(i < 2 for i in live_supports)
        if not recovering and not supports_ok(live_supports):
            continue
        base = {i: view["anchors"][i] for i in supports}  # where each support actually is, not the hold centre
        r = limb_root(view["pose"], specs[limb])
        for hid in sorted(world["route"]["holds"]):
            if hid in occupied or view["blocked"].get((limb, hid), -1) > view["t"]:
                continue
            if limb < 2 and world["route"]["holds"][hid]["kind"] == "foot":
                continue
            target = point(world, limb, hid)
            if math.dist(r, target) > specs[limb].reach + REACH_SLACK:
                continue
            pose = search(specs, {**base, limb: target}, (x, y + style.reach_lift_m, tilt_for(style, view["pose"], target)),
                          radius=0.45, step=0.075, solve=solve)
            if pose is None and after_finish:
                for angle in dict.fromkeys((th, 0.0, -0.3, 0.3)):
                    pose = search(specs, {**base, limb: target}, (x, y, angle), radius=0.2, step=0.04, solve=solve)
                    if pose is not None:
                        break
            if pose is None:
                continue
            f = _features(world, style, view, limb, hid, pose, supports)
            out.append({"limb": limb, "hold": hid, "pose": pose, "score": _score(style, view, limb, f, world["weight"]), "features": f})
    if not lookahead:
        return out
    out += dyno.candidates(world, style, view, attached, {(c["limb"], c["hold"]) for c in out},
                         lambda limb, hid, pose, supports: _features(world, style, view, limb, hid, pose, supports),
                         lambda limb, f: _score(style, view, limb, f, world["weight"]))
    if len(attached) >= 3:
        gx, gy = view["goal"]
        d = math.dist((x, y), (gx, gy)) or 1.0
        prefer = (x + REPOSITION_STEP * (gx - x) / d, y + REPOSITION_STEP * (gy - y) / d, th)
        pose = search(specs, {i: view["anchors"][i] for i in attached}, prefer, radius=0.2, step=0.05, solve=solve)
        if pose is not None and math.dist(pose[:2], (x, y)) > 0.05:
            f = _features(world, style, view, None, None, pose, attached)
            out.append({"limb": None, "hold": None, "pose": pose, "score": _score(style, view, None, f, world["weight"]), "features": f})
    # deterministic: best score, then hands before feet, then hold id
    ranked = sorted(out, key=lambda c: (-c["score"], 9 if c["limb"] is None else c["limb"], c["hold"] or ""))

    if after_finish:
        highest = max((world["route"]["holds"][h]["y"] for i, h in attached.items() if i < 2), default=y)
        for move in ranked[:4]:
            limb = move["limb"]
            if limb is None or limb < 2 or move.get("dyno"):
                continue
            projected = list(placed)
            anchors = list(view["anchors"])
            projected[limb] = move["hold"]
            anchors[limb] = point(world, limb, move["hold"])
            next_view = dict(view, pose=move["pose"], placed=projected, contacts=projected, anchors=anchors, tips=anchors)
            if any(next_move["limb"] < 2 and world["route"]["holds"][next_move["hold"]]["y"] > highest
                   for next_move in candidates(world, style, next_view, lookahead=False)):
                return [move] + [other for other in ranked if other is not move]
    return ranked


def prepare_pose(world, style, view, move):
    # before letting go: a pose that keeps every current contact, nearest the reach pose shifted onto the
    # supports that stay and lowered by the crouch
    pts = {i: view["anchors"][i] for i, h in enumerate(view["placed"]) if h is not None}
    stay = [pts[i] for i in pts if i != move["limb"]]
    cx = sum(q[0] for q in stay) / len(stay) if stay else view["pose"][0]
    rx, ry, rth = move["pose"]
    side = 1 if cx >= rx else -1
    drop = world["leg_length"] * (1 - math.cos(style.prepare_knee_bend_rad / 2))  # hip-to-foot shortening from bending the knee
    prefer = (rx + side * style.prepare_shift_m, ry - drop, rth)
    return search(world["specs"], pts, prefer, radius=0.45, step=0.05) or view["pose"]
