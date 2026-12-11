import json
import math
from functools import partial
from pathlib import Path

from src.controller.genome import GENES
from src.ga.runner import run
from src.sim.episode import evaluate, evaluate_qd, run_episode
from src.video.clips import evenly_spread, improved_generations, next_version
from src.video.render import write_progression

ROOT = Path(__file__).resolve().parents[1]
ROUTE_PATH = ROOT / "routes" / "dyno_wall.json"


def write_checkpoint(path, generation, options, route):
    """Save the best genome so far; write then rename, so a stop or crash never leaves half a file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"gen": generation["gen"], "best_score": generation["best_score"],
                                     "best_genome": generation["best_genome"], "evaluations": generation["evaluations"],
                                     "route": route.name, "seed": options.seed, "seed_from": options.seed_from}))
    temporary.replace(path)


def report(checkpoint_path, options, route, generation):
    print(f"gen {generation['gen']:3d}  best {generation['best_score']:.3f}  evaluations {generation['evaluations']}  "
          f"diversity {generation['diversity']:.3f}" + (f"  cells {generation['cells']}" if "cells" in generation else ""),
          flush=True)
    write_checkpoint(checkpoint_path, generation, options, route)


def run_search(config, route, options, stop_file):
    ga_settings = dict(config["ga"], max_evaluations=math.inf if options.forever else options.evals)
    if options.forever:
        ga_settings["max_generations_without_gain"] = None
    seeds = [json.loads(Path(path).read_text())["best_genome"] for path in options.seed_from]
    checkpoint_path = options.output_dir / f"{route.name}_best_so_far.json"
    shared = dict(workers=options.workers, seeds=seeds, stop=stop_file.exists,
                  on_generation=partial(report, checkpoint_path, options, route))
    if options.qd:
        return run(partial(evaluate_qd, config, route), len(GENES), ga_settings, options.seed, archive_share=0.5,
                   **shared)
    return run(partial(evaluate, config, route), len(GENES), ga_settings, options.seed, **shared)


def save_run(path, result, config, route, options):
    winner = run_episode(config, route, result["best_genome"])
    record = dict(result, genes=[gene.name for gene in GENES], route=route.name, seed=options.seed,
                  seed_from=options.seed_from, qd=options.qd, config=config, finish=winner["finish"])
    with path.open("x") as file:
        json.dump(record, file, indent=1)
    print(f"run -> {path}")


def render_clips(video_path, result, config, route):
    clips = evenly_spread(improved_generations(result["history"]), config["video"]["max_clips"])
    for clip in clips:  # replay integrity: the stored genome must reproduce its stored fitness
        again = evaluate(config, route, clip["best_genome"])
        if again != clip["best_score"]:
            raise RuntimeError(f"replay mismatch at generation {clip['gen']}: {again} != {clip['best_score']}")
    write_progression(video_path, config, route, route.name, clips,
                      lambda genome, on_frame: run_episode(config, route, genome, on_frame=on_frame))
    print(f"{len(clips)} clips -> {video_path}")


def train(config, route, options):
    options.output_dir.mkdir(parents=True, exist_ok=True)
    stop_file = options.output_dir / "STOP"
    stop_file.unlink(missing_ok=True)

    result = run_search(config, route, options, stop_file)
    if stop_file.exists():
        print(f"stopped early at generation {result['history'][-1]['gen']}: saving the best so far", flush=True)
        stop_file.unlink()

    existing = [name.removesuffix(".json") + ".mp4" if name.endswith(".json") else name
                for name in (path.name for path in options.output_dir.iterdir())]
    video_path = options.output_dir / next_version(route.name, existing)
    save_run(video_path.with_suffix(".json"), result, config, route, options)
    if not options.no_video:
        render_clips(video_path, result, config, route)
