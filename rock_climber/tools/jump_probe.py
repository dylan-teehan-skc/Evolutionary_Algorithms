"""Physics check of each jump: can this body catch it, and which jump settings work?

    uv run python -m tools.jump_probe [climber.json]      (default: results/climbers/best_climber.json)

Replays the saved climber on the dyno wall to find the stance it launches each jump from, then retries every jump
from that stance with only that jump allowed, over a grid of the three jump genes. Prints, per jump, how many
settings caught it and the closest miss. Changes nothing.
"""
import itertools
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import yaml

import src.controller.control as control_module
from src.controller.control import control, make_world, start
from src.controller.genome import GENES, decode
from src.controller.interface import JumpProgress
from src.sim.climber import Climber
from src.sim.episode import run_episode
from src.walls.routes import load

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
WALL = load(ROOT / "routes" / "dyno_wall.json")
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
ATTEMPT_SECONDS = 6.0


def launch_stances(genome):
    """{jump hold: the last four-limb stance the climber held before its first jump move toward that hold}."""
    frames = []
    run = run_episode(CONFIG, WALL, genome, on_frame=lambda climber, observation: frames.append(
        (observation.t, tuple(observation.placed))))
    stances = {}
    for target in WALL.jump_holds:
        launch_time = next((t for t, limb, hold_id in run["moves"] if hold_id == target and limb in (0, 1)), None)
        if launch_time is None:
            continue
        four_limb = [placed for t, placed in frames if t <= launch_time and None not in placed and len(set(placed)) == 4]
        if four_limb:
            stances[target] = list(four_limb[-1])
    return stances


def attempt(stance, target, genome):
    """Start in `stance` and allow only jumps to `target`. Returns (outcome, closest miss in m, whether it jumped)."""
    route = replace(WALL, start=stance)
    style = decode(genome)
    climber, world = Climber(CONFIG, route), make_world(CONFIG, route)
    hold = route.holds[target]
    state, progress = start(climber.observe()), JumpProgress(armed_jump=target)
    all_candidates = control_module.candidates
    control_module.candidates = lambda world, style, view: [option for option in all_candidates(world, style, view)
                                                            if option.is_jump and option.hold == target]
    jumped, closest, held_since = False, None, None
    try:
        for _ in range(round(ATTEMPT_SECONDS / CONFIG["physics"]["control_tick_seconds"])):
            observation = climber.observe()
            move = state.move
            if move is not None and move.is_jump:
                jumped = True
                if state.released_at is not None:
                    miss = max(0.0, math.dist(observation.tips[move.limb], (hold.x, hold.y)) - hold.radius)
                    closest = miss if closest is None else min(closest, miss)
            if target in observation.placed[:2]:
                held_since = observation.t if held_since is None else held_since
                if observation.t - held_since >= CONFIG["fitness"]["checkpoint_hold_seconds"]:
                    return "caught", 0.0, jumped
            else:
                held_since = None
            state, command = control(style, world, state, observation, progress)
            climber.apply(command)
    finally:
        control_module.candidates = all_candidates
    broke = any(event[2] == "break" and event[3] == target for event in climber.events)
    return ("broke" if broke else "missed" if jumped else "no jump offered"), closest, jumped


def with_jump_genes(genome, crouch, leg_speed, release_delay):
    values = dict(zip((gene.name for gene in GENES), genome), jump_willingness=1.0, jump_crouch_m=crouch,
                  jump_leg_speed=leg_speed, jump_release_delay_seconds=release_delay)
    return [values[gene.name] for gene in GENES]


def main():
    climber_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "climbers" / "best_climber.json"
    genome = json.loads(climber_path.read_text())["best_genome"]
    for target, stance in launch_stances(genome).items():
        hold = WALL.holds[target]
        print(f"\n== {target} ({hold.kind}, {hold.capacity:.0f} N) at ({hold.x:.2f}, {hold.y:.2f}) from {stance}")
        outcomes, best_miss = {}, None
        for setting in itertools.product(GRID, GRID, GRID):
            outcome, closest, _ = attempt(stance, target, with_jump_genes(genome, *setting))
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            if outcome != "caught" and closest is not None and (best_miss is None or closest < best_miss[0]):
                best_miss = (closest, setting)
        print(f"   outcomes over {len(GRID) ** 3} settings: {outcomes}")
        if best_miss:
            print(f"   closest miss {best_miss[0]:.3f} m at crouch, leg speed, release delay genes {best_miss[1]}")


if __name__ == "__main__":
    main()
