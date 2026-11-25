import copy
import json
import random

# per kind: hand capacity (N) and whether the hold is small (precision); feet may stand on any hold
KINDS = {"jug": 400.0, "crimp": 250.0, "sloper": 200.0, "pinch": 300.0, "foot": 150.0, "button": 400.0}  # button: the FINISH plate, hands only


def from_dict(d):
    # holds arrive as [id, x, y, radius, kind] rows (compact JSON) and leave as dicts keyed by id
    holds, dupes = {}, []
    for hid, x, y, r, kind in d["holds"]:
        if hid in holds:
            dupes.append(hid)
        holds[hid] = {"id": hid, "x": float(x), "y": float(y), "r": float(r), "kind": kind, "capacity": KINDS[kind]}
    return {"name": d["name"], "seconds": float(d["seconds"]), "holds": holds, "start": list(d["start"]),
            "checkpoints": [tuple(map(float, c)) for c in d["checkpoints"]], "dupes": dupes, "finish": d.get("finish"),
            "top": d.get("top"), "finish_requires_dyno": d.get("finish_requires_dyno", False),
            "dynos": list(d.get("dynos") or ([d["finish"]] if d.get("finish") else [])),  # jump targets, in order
            "jump_gates": d.get("jump_gates"),  # per jump: checkpoints verified before it is allowed
            "caught": d.get("caught", 0)}  # jumps already caught at the start (post-catch probes and exit training)


def load(path):
    return from_dict(json.loads(path.read_text()))


def problems(route):
    out = [f"duplicate hold id {h}" for h in route["dupes"]]
    start = route["start"]
    if len(start) != 4 or len(set(start)) != 4:
        out.append("start holds must be 4 distinct holds")
    out += [f"unknown start hold {h}" for h in start if h not in route["holds"]]
    if not route["checkpoints"]:
        out.append("no checkpoints")
    out += [f"hold {h['id']} radius must be positive" for h in route["holds"].values() if h["r"] <= 0]
    if route.get("finish") is not None and route["finish"] not in route["holds"]:
        out.append(f"unknown finish hold {route['finish']}")
    if route.get("finish_requires_dyno") and not route.get("dynos"):
        out.append("dyno finish requires a jump hold")
    out += [f"unknown jump hold {h}" for h in route.get("dynos", []) if h not in route["holds"]]
    top = route.get("top")
    if top is not None and (top not in route["holds"] or top in route.get("dynos", []) or route["holds"][top]["kind"] == "foot"):
        out.append(f"invalid top hold {top}")
    return out


def jitter(route, seed, amount):
    # seeded variant: every hold moves up to `amount` in x and y; ids, kinds and checkpoints stay
    rng = random.Random(seed)
    out = copy.deepcopy(route)
    for k in sorted(out["holds"]):
        out["holds"][k]["x"] += rng.uniform(-amount, amount)
        out["holds"][k]["y"] += rng.uniform(-amount, amount)
    return out


def scatter(seed, x_half, y_lo, y_hi, spacing, fixed, tries=4000, kinds=("jug", "jug", "jug", "pinch", "sloper", "crimp"),
            radius=(0.05, 0.07)):
    # seeded Poisson-disk wall: fixed holds first, then random holds no closer than `spacing` to any other
    rng = random.Random(seed)
    holds = [list(h) for h in fixed]
    for _ in range(tries):
        x, y = round(rng.uniform(-x_half, x_half), 3), round(rng.uniform(y_lo, y_hi), 3)
        if all((x - h[1]) ** 2 + (y - h[2]) ** 2 >= spacing ** 2 for h in holds):
            holds.append([f"h{len(holds)}", x, y, round(rng.uniform(*radius), 3), rng.choice(kinds)])
    return holds
