# Physics check (Gate E for each jump on a multi-jump wall): can this body actually catch each jump target?
#   cd rock_ga && nice -n 10 ../.venv/bin/python -m tools.jump_probe [route.json] [seed_run.json]
# For each jump: start the real climber in the setter's launch stance below it (the static climb's end), allow only
# dynos to that target, and sweep the three physical jump genes (crouch_amp, leg_speed, release_delay) over a grid,
# once with the seed champion's other genes and once with Gate E's go-up genes. A catch = the target held 0.25 s.
# Read-only: changes nothing; one process (one core). Prints per jump: catches, best near miss, hand breaks.
import itertools
import json
import math
import sys
from pathlib import Path

import yaml

import src.controller.controller as controller
from src.controller.controller import control, make_world, start
from src.controller.genome import LAYOUT, decode, extend
from src.body.kinematics import limbs
from src.walls.routes import from_dict
from src.walls.wall_builder import _catch_stance, _start, climb_statically
from src.sim.climber import Climber

HERE = Path(__file__).resolve().parents[1]
ARGS = sys.argv[1:] if __name__ == "__main__" else []  # imported (e.g. by tests): the shipped wall and seed
ROUTE = Path(ARGS[0]) if len(ARGS) > 0 else HERE / "routes" / "dyno_wall.json"
SEED = Path(ARGS[1]) if len(ARGS) > 1 else HERE / "results" / "graded_walls" / "V3" / "V3_graded_dyno_v3.json"
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
GO_UP = dict(w_progress=1.0, w_distance=0.0, w_capacity=0.0, w_support=0.0, w_future=0.0, w_revisit=0.0,
             hand_pref=1.0, foot_pref=0.0, lr_bias=1.0)
SECONDS = 6.0

config = yaml.safe_load((HERE / "config.yaml").read_text())
raw = json.loads(ROUTE.read_text())
specs, foot = limbs(config["body"]), config["body"]["foot_radius"]
names = [n for n, _, _ in LAYOUT[3]]
seed_genes = dict(zip(names, extend(json.loads(SEED.read_text())["best_genome"], 3)))
real_candidates = controller.candidates


def launch_stances():
    # the stance the setter's own static climb ends in below each jump (start, then after each previous catch)
    out, start_holds = {}, list(raw["start"])
    for target in raw["dynos"]:
        route = from_dict(dict(raw, start=start_holds))
        _, placed, _ = climb_statically(specs, foot, route)
        out[target] = placed
        start_holds = _catch_stance(specs, foot, raw["holds"], target)
    return out


def attempt(route, target, genes):
    p = decode([genes[n] for n in names])
    man, world = Climber(config, route), make_world(config, route)
    hold = route["holds"][target]
    state, ticks, dt = start(man.observe()), round(SECONDS / config["body"]["dt"]), config["body"]["dt"]
    state["finish"] = target
    controller.candidates = lambda w, pp, view: [c for c in real_candidates(w, pp, view)
                                                 if c.get("dyno") and c["hold"] == target]
    tried, closest, since = False, None, None
    try:
        for _ in range(ticks):
            obs = man.observe()
            move = state["move"]
            if move and move.get("dyno"):
                tried = True
                if state.get("released") is not None:
                    tip = obs["tips"][move["limb"]]
                    d = max(0.0, math.dist(tip, (hold["x"], hold["y"])) - hold["r"])
                    closest = d if closest is None else min(closest, d)
            if target in obs["placed"][:2]:
                since = obs["t"] if since is None else since
                if obs["t"] - since >= config["fitness"]["hold_seconds"]:
                    return "caught", 0.0, tried
            else:
                since = None
            state, cmd = control(p, world, state, obs)
            for i in cmd["release"]:
                man.release(i)
            for i, h in cmd["place"]:
                man.place_foot(i, h)
            for i, h in cmd["grip"]:
                man.grip(i, h)
            man.step(cmd["rates"], cmd["slack"])
    finally:
        controller.candidates = real_candidates
    broke = any(e[2] == "break" and e[3] == target for e in man.events)
    return ("broke" if broke else "missed" if tried else "no dyno offered"), closest, tried


if __name__ == "__main__":
    for target, placed in launch_stances().items():
        route = from_dict(dict(raw, start=placed))
        h = route["holds"][target]
        print(f"\n== {target} ({h['kind']}, {h['capacity']:.0f} N) at ({h['x']:.2f}, {h['y']:.2f}) from {placed}")
        tally, best = {}, None
        for base_name, base in (("seed genes", seed_genes), ("go-up genes", {**seed_genes, **GO_UP})):
            for crouch, leg, delay in itertools.product(GRID, GRID, GRID):
                genes = dict(base, dyno_trigger=1.0, crouch_amp=crouch, leg_speed=leg, release_delay=delay)
                outcome, closest, _ = attempt(route, target, genes)
                tally[outcome] = tally.get(outcome, 0) + 1
                if outcome == "caught" or (closest is not None and (best is None or closest < best[0])):
                    best = (closest or 0.0, base_name, crouch, leg, delay, outcome) if outcome != "caught" or best is None \
                        or best[5] != "caught" else best
        print(f"   outcomes over {2 * len(GRID) ** 3} tries: {tally}")
        print(f"   best: {best[5]} | miss {best[0]:.3f} m | {best[1]} crouch {best[2]} leg {best[3]} delay {best[4]}"
              if best else "   no attempt got airborne")
