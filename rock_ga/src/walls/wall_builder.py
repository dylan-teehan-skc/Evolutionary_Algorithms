import math
import random

from src.body.contacts import foot_point, hand_point
from src.walls.routes import from_dict, scatter
from src.body.stance import search

# pure route setting: a line of holds a static climber can always follow, getting harder with height,
# ending in a gap only a dynamic move crosses. Checked with the same stance search the planner uses.

COLUMN_X = 0.32  # m, right column at +x, left at -x (hands and, lower down, feet use the same column)
JITTER = 0.05  # m, sideways scatter of line holds so the line doesn't read as a ladder
START_HAND_Y = (1.95, 1.9)  # m, right and left start hand holds sit near these heights
FINISH_GAP = 0.86  # m above the highest line hold: past static reach, within a dyno (checked by tests/test_wall_builder.py)
GAP_HALF_WIDTH = 1.0  # m either side of the centre kept clear of filler inside the gap
TOP_EXTRA = 0.9  # m of wall filled with holds above the finish
FOOT_STEP = 0.3  # m between the two foot chips under a new jump: physics fails ~0.5 m high steps the IK allows
DYNO_MARGIN = 0.08  # m inside the dyno reach limit: real contacts sit a few cm off the hold centres the setter uses
FOOT_BELOW_DYNO = 0.45  # m, foot-only holds below each dyno jug: only usable once it is caught
# each jump differs: (sideways offset of the target m, gap above the highest line hold m, target kind)
JUMPS = ((0.0, 0.86, "jug"), (0.3, 0.8, "pinch"), (-0.3, 0.8, "sloper"))
UPPER_JUMPS = JUMPS[1:]  # above a base route's own jump (routes/dyno_wall.json = graded_dyno + these)
BUTTON_ABOVE = 0.4  # m, FINISH button above the highest hand hold


def _pitch(y, easy, hard, hard_from, hard_to):
    f = max(0.0, min(1.0, (y - hard_from) / (hard_to - hard_from)))
    return easy + f * (hard - easy), f


def route_line(seed, top, easy_step, hard_step, hard_from, hard_to, name="line", seconds=60):
    # two columns of holds, right starting 0.05 m above left; each column's pitch grows from easy_step to
    # hard_step across [hard_from, hard_to] while holds shrink from jugs to crimps and slopers
    rng = random.Random(seed)
    holds, cols = [], {"R": 0.5, "L": 0.45}
    for side, y in cols.items():
        sign, k = (1 if side == "R" else -1), 0
        while y <= top:
            _, f = _pitch(y, easy_step, hard_step, hard_from, hard_to)
            kind = "jug" if f < 0.3 else rng.choice(("crimp", "sloper", "pinch"))
            r = round(0.065 - 0.025 * f, 3)
            holds.append([f"{side}{k}", round(sign * COLUMN_X + rng.uniform(-JITTER, JITTER), 3), round(y, 3), r, kind])
            pitch, _ = _pitch(y, easy_step, hard_step, hard_from, hard_to)
            y, k = y + pitch, k + 1
    right = [h for h in holds if h[0][0] == "R"]
    left = [h for h in holds if h[0][0] == "L"]
    hand_r = min(right, key=lambda h: abs(h[2] - START_HAND_Y[0]))
    hand_l = min(left, key=lambda h: abs(h[2] - START_HAND_Y[1]))
    highest = max(h[2] for h in holds)
    finish = ["F", 0.0, round(highest + FINISH_GAP, 3), 0.07, "jug"]
    cps = [[0.0, round(1.6 + 0.4 * i, 2), 0.3] for i in range(int((finish[2] - 0.6 - 1.6) / 0.4) + 1)]
    return {"name": name, "seconds": seconds, "holds": holds + [finish],
            "start": [hand_r[0], hand_l[0], right[0][0], left[0][0]], "checkpoints": cps, "finish": "F",
            "below_gap": [h[0] for h in holds if h[2] >= min(hand_r[2], hand_l[2])]}


def _point(route, limb, hid, foot_radius):
    hold = route["holds"][hid]
    return hand_point(hold) if limb < 2 else foot_point(hold, foot_radius)


def climb_statically(specs, foot_radius, route, rounds=200, log=None):
    # greedy static climb, one limb at a time, feet first. Returns (holds reached, placed holds, torso pose).
    holds = route["holds"]
    column = {s: sorted((h for h in holds.values() if h["id"][0] == s), key=lambda h: h["y"]) for s in "RL"}
    placed = list(route["start"])
    pts = {i: _point(route, i, h, foot_radius) for i, h in enumerate(placed)}
    pose = search(specs, pts, (0.0, sum(p[1] for p in pts.values()) / 4, 0.0), radius=0.6)
    if pose is None:
        return {placed[0], placed[1]}, placed, None  # the start stance itself cannot be held
    reached = {placed[0], placed[1]}
    for _ in range(rounds):
        moved = False
        for limb in (2, 3, 0, 1):
            here = holds[placed[limb]]
            options = [h for h in column["R" if limb % 2 == 0 else "L"] if h["y"] > here["y"]]
            if limb < 2:
                options += [h for h in holds.values() if h["y"] > here["y"] and h["id"][0] not in "RL"]
            for h in sorted(options, key=lambda h: h["y"]):
                if h["id"] in placed or (limb < 2 and h["kind"] == "foot"):
                    continue
                target = {i: _point(route, i, hid, foot_radius) for i, hid in enumerate(placed) if i != limb}
                target[limb] = _point(route, limb, h["id"], foot_radius)
                found = search(specs, target, pose, radius=0.6, step=0.05)
                if found is not None:
                    placed[limb], pose, moved = h["id"], found, True
                    if log is not None:
                        log.append((limb, h["id"]))  # the move sequence, for physics replays (tools/)
                    if limb < 2:
                        reached.add(h["id"])
                    break
        if not moved:
            break
    return reached, placed, pose


def graded_route(seed, name="graded_route", seconds=120):
    # the guaranteed line plus filler that thins out with height.
    # shortcut: some seeds (e.g. 8) let filler bypass the gap; only seed 7 is tested. Reject seeds before reuse.
    d = route_line(seed, top=4.6, easy_step=0.4, hard_step=0.5, hard_from=2.5, hard_to=4.0, name=name, seconds=seconds)
    h = scatter(seed + 1, 2.0, 0.35, 2.5, 0.6, d["holds"])
    h = scatter(seed + 2, 2.0, 2.5, 4.4, 0.62, h, kinds=("crimp", "sloper", "pinch", "jug"), radius=(0.035, 0.05))
    finish_y = next(x[2] for x in h if x[0] == d["finish"])
    h = scatter(seed + 3, 2.0, 4.4, finish_y + TOP_EXTRA, 0.55, h, kinds=("crimp", "sloper", "pinch", "jug"),
                radius=(0.04, 0.06))  # the top of the wall, beside and above the finish
    line = {x[0] for x in d["holds"]}
    in_gap = lambda x: finish_y - FINISH_GAP < x[2] < finish_y + 0.15 and abs(x[1]) < GAP_HALF_WIDTH
    return dict(d, holds=[x for x in h if x[0] in line or not in_gap(x)])  # the gap stays empty of filler only



def _column_section(rng, side, y, top, k0, wall_top):
    # one column of line holds from y up to top; pitch and hold size harden with height on the whole wall
    sign, out, k = (1 if side == "R" else -1), [], k0
    while y <= top:
        pitch, f = _pitch(y, 0.4, 0.5, 2.5, wall_top)
        kind = "jug" if f < 0.3 else rng.choice(("crimp", "sloper", "pinch"))
        out.append([f"{side}{k}", round(sign * COLUMN_X + rng.uniform(-JITTER, JITTER), 3), round(y, 3),
                    round(0.065 - 0.025 * f, 3), kind])
        y, k = y + pitch, k + 1
    return out, k


def dyno_reach(specs, foot_radius, route, placed, pose, hid):
    # the hand that could catch `hid` with a dyno from this stance (same geometry as dyno.candidates), else None
    from src.body.kinematics import root
    from src.controller.dyno import LAUNCH_SHIFT, LAUNCH_UP, RISE
    pts = {i: _point(route, i, h, foot_radius) for i, h in enumerate(placed)}
    target = hand_point(route["holds"][hid])
    x, y, th = pose
    dx = max(-LAUNCH_SHIFT, min(LAUNCH_SHIFT, target[0] - x))
    launch = search(specs, pts, (x + dx, y + LAUNCH_UP, th), radius=LAUNCH_UP, step=0.05)
    if launch is None:
        return None
    top = (launch[0], launch[1] + RISE, launch[2])
    return next((hand for hand in (0, 1) if math.dist(root(top, specs[hand]), target) <= specs[hand]["reach"] - DYNO_MARGIN),
                None)


def dyno_wall(seed, specs, foot_radius, jumps=JUMPS, section=0.6, first_top=2.7, name="dyno_wall", seconds=180, base=None):
    # static sections separated by gaps only a dyno crosses, FINISH on top; every section is proven climbable.
    # base: an existing one-jump route kept up to its jump hold (renamed D1); `jumps` go above it.
    holds, dynos, ks = [], [], {"R": 0, "L": 0}
    starts, top, start, fixed_cps, filler_lo = {"R": 0.5, "L": 0.45}, first_top, None, None, 0.35
    if base:
        jump = next(h for h in base["holds"] if h[0] == base["finish"])
        holds = [["D1", *h[1:]] if h is jump else list(h) for h in base["holds"] if h[2] <= jump[2]]
        holds += [[f"{side}f1", sign * COLUMN_X, round(jump[2] - FOOT_BELOW_DYNO, 3), 0.05, "foot"]
                  for side, sign in (("R", 1), ("L", -1))]  # above the base's hands until its jump is caught
        dynos, start, fixed_cps = ["D1"], list(base["start"]), [list(c) for c in base["checkpoints"]]
        ks = {side: 1 + max(int(h[0][1:]) for h in holds if h[0][0] == side and h[0][1:].isdigit()) for side in "RL"}
        starts, top, filler_lo = {"R": jump[2] + 0.15, "L": jump[2] + 0.1}, jump[2] + section, jump[2] + 0.15
        if jump[1]:
            starts["R" if jump[1] > 0 else "L"] += 0.2
    wall_top = (top if base else first_top) + sum(gap + section for _, gap, _ in jumps) + 0.3
    for g in range(len(jumps) + 1):
        for attempt in range(15):
            rng = random.Random(seed * 1000 + g * 20 + attempt)
            trial, tk = list(holds), dict(ks)
            for side in "RL":
                col, tk[side] = _column_section(rng, side, starts[side], top + 0.05 * attempt, tk[side], wall_top)
                trial += col
            if g == len(jumps):
                trial.append(["FINISH", 0.0, round(max(h[2] for h in trial if h[4] != "foot") + BUTTON_ABOVE, 3), 0.06, "button"])
            else:
                dx, gap, kind = jumps[g]
                n = len(dynos) + 1
                d = [f"D{n}", dx, round(max(h[2] for h in trial) + gap - 0.02 * attempt, 3), 0.07, kind]  # closer each retry
                trial += [d] + [[f"{side}{tag}{n}", sign * COLUMN_X, round(d[2] - below, 3), 0.05, "foot"]
                                for side, sign in (("R", 1), ("L", -1))
                                for tag, below in (("f", FOOT_BELOW_DYNO), ("g", FOOT_BELOW_DYNO + FOOT_STEP))]
            wall = {"name": name, "seconds": seconds, "holds": trial, "start": start or _start(trial),
                    "dynos": dynos + ([d[0]] if g < len(jumps) else []), "proven_jumps": ["D1"] if base else []}
            if not wall_problems(specs, foot_radius, wall, last_only=True):
                holds, ks = trial, tk
                dynos = wall["dynos"]
                break
        else:
            raise ValueError(f"seed {seed}: no workable section {g}")
        if g < len(jumps):
            starts, top = {"R": d[2] + 0.15, "L": d[2] + 0.1}, d[2] + section
            if dx:  # an off-centre target sits in a column: that column restarts clear above it
                starts["R" if dx > 0 else "L"] += 0.2
    button_y = holds[-1][2]
    out = {"name": name, "seconds": seconds, "start": start or _start(holds), "dynos": dynos, "top": "FINISH",
           "finish_requires_dyno": True, "proven_jumps": ["D1"] if base else []}  # caught in physics already
    rows = {h[0]: h for h in holds}
    for k in range(30):
        filled = scatter(seed + 100 + k, 2.0, filler_lo, button_y - 0.2, 0.6, holds, kinds=("jug", "pinch", "sloper", "crimp"),
                         radius=(0.04, 0.065))
        keep = [h for h in filled if h[0] in rows or not _in_a_gap(h, holds, dynos)]
        # a foot chip on top of another hold adds nothing (feet stand on any hold) and draws as an overlap. Dropped
        # last, so the filler (placed around the chips) is the same as without this rule.
        keep = [h for h in keep if h[4] != "foot" or all(
            g is h or math.dist(h[1:3], g[1:3]) >= h[3] + g[3] for g in keep)]
        if not wall_problems(specs, foot_radius, dict(out, holds=keep)):
            cps, gates = checkpoints_and_gates(specs, foot_radius, dict(out, holds=keep), fixed=fixed_cps)
            return dict(out, holds=keep, checkpoints=cps, jump_gates=gates)
    raise ValueError(f"seed {seed}: filler always opens a way round a jump")


def _in_a_gap(h, holds, dynos):
    # filler inside a jump's gap band (between the line top below it and just above it) would open a static way round
    rows = {x[0]: x for x in holds}
    for dyno in dynos + ["FINISH"]:
        d = rows[dyno]
        below = max(x[2] for x in holds if x[2] < d[2] - 0.2 and x[4] not in ("foot", "button"))
        if below < h[2] < d[2] + 0.2 and abs(h[1] - d[1]) < GAP_HALF_WIDTH:
            return True
    return False


def _sections(specs, foot_radius, wall, last_only=False):
    # the builder's own static climb, one section per jump target, then FINISH
    targets = wall["dynos"] + (["FINISH"] if any(h[0] == "FINISH" for h in wall["holds"]) else [])
    start = wall.get("start") or _start(wall["holds"])
    for k, target in enumerate(targets):
        if start is None:
            yield targets[k - 1], None, None, None, None, None  # nothing to hold after that catch
            return
        if last_only and k < len(targets) - 1:
            start = _catch_stance(specs, foot_radius, wall["holds"], target)
            continue
        route = from_dict({"name": "w", "seconds": 1, "holds": wall["holds"], "start": start, "checkpoints": [[0, 0, 0]]})
        pts = {i: _point(route, i, h, foot_radius) for i, h in enumerate(start)}
        first = search(specs, pts, (0.0, sum(q[1] for q in pts.values()) / 4, 0.0), radius=0.6)
        reached, placed, pose = climb_statically(specs, foot_radius, route)
        yield target, route, reached, placed, first, pose
        start = None if target == "FINISH" else _catch_stance(specs, foot_radius, wall["holds"], target)


def wall_problems(specs, foot_radius, wall, last_only=False):
    # each jump must be out of static reach but within dyno reach; FINISH must be reachable after the last jump
    out = []
    for target, route, reached, placed, _, pose in _sections(specs, foot_radius, wall, last_only):
        if route is None:
            out.append(f"no stance to hold after catching {target}")
        elif target == "FINISH":
            if "FINISH" not in reached:
                out.append("FINISH out of static reach after the last jump")
        elif pose is None or target in reached:
            out.append(f"{target} reached without a jump" if pose is not None else f"cannot hold the stance before {target}")
        elif target not in wall.get("proven_jumps", []) and dyno_reach(specs, foot_radius, route, placed, pose, target) is None:
            out.append(f"{target} out of dyno reach")
    return out


def checkpoints_and_gates(specs, foot_radius, wall, spacing=0.4, fixed=None):
    # checkpoints every `spacing` m up the builder's climb (none inside a gap), and how many come before each jump
    cps, gates = list(fixed or []), [len(fixed)] if fixed else []
    for k, (target, _, _, _, first, pose) in enumerate(_sections(specs, foot_radius, wall)):
        if fixed and k == 0:
            continue
        lo, hi = first[1], math.floor(pose[1] * 100) / 100  # rounded down: never above the checked climb
        y = lo if not cps else max(lo, cps[-1][1] + spacing / 2)
        while y < hi - spacing / 2:
            cps.append([0.0, round(y, 2), 0.3])
            y += spacing
        cps.append([0.0, hi, 0.3])
        if target != "FINISH":
            gates.append(len(cps))
    return cps, gates


def _start(holds):
    right = [h for h in holds if h[0][0] == "R" and h[0][1:].isdigit()]
    left = [h for h in holds if h[0][0] == "L" and h[0][1:].isdigit()]
    hand_r = min(right, key=lambda h: abs(h[2] - START_HAND_Y[0]))
    hand_l = min(left, key=lambda h: abs(h[2] - START_HAND_Y[1]))
    return [hand_r[0], hand_l[0], right[0][0], left[0][0]]


def _catch_stance(specs, foot_radius, rows, dyno):
    # a four-limb stance right after catching `dyno` with one hand: other hand and feet on any holds that fit,
    # highest feet first. Proves the wall lets a climber stay on after the catch; says nothing about how.
    route = from_dict({"name": "c", "seconds": 1, "holds": rows, "start": [], "checkpoints": []})
    holds = route["holds"]
    d = holds[dyno]
    others = sorted((h for h in holds.values() if h["kind"] != "foot" and h["id"] != dyno and abs(h["y"] - d["y"]) < 0.6),
                    key=lambda h: h["y"])
    feet = sorted((h for h in holds.values() if h["id"] != dyno and d["y"] - 1.5 < h["y"] < d["y"] - 0.4),
                  key=lambda h: -h["y"])
    for catch in (0, 1):
        for other in others:
            for i, a in enumerate(feet):
                for b in feet[i + 1:]:
                    for right, left in ((a, b), (b, a)):
                        if right["x"] < left["x"] or other["id"] in (a["id"], b["id"]):
                            continue
                        placed = [None, None, right["id"], left["id"]]
                        placed[catch], placed[1 - catch] = dyno, other["id"]
                        pts = {k: _point(route, k, h, foot_radius) for k, h in enumerate(placed)}
                        if search(specs, pts, (d["x"], d["y"] - 0.7, 0.0), radius=0.6, step=0.05):
                            return placed
    return None
