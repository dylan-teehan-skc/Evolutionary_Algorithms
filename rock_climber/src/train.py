# Training run: evolve one controller version on one route, save the run, render a progression video.
# Called by main.py; see `python main.py --help`.
#   python main.py                       V3, budget from config.yaml
#   python main.py --evals 5000          overnight-sized run
#   python main.py --seed-from results/V3/a.json results/V3/b.json   (each champion joins generation 0)
#   python main.py --stages 2 3          also score each genome from the post-catch stances of jumps 2 and 3
#   python main.py --resume-after 2     curriculum: train only on the climb after catching jump 2, then --seed-from it
#   python main.py --qd                  MAP-Elites archive: half the parents come from the best climber per cell
#   python main.py --islands 4           4 populations that swap their best every --migrate-every generations
import argparse
import json
import math
from functools import cache
from functools import lru_cache
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import yaml

from src.video.clips import improved_generations, next_version, spread
from src.scoring.fitness import score as standard_score
from src.controller.genome import GENOME_LENGTH, GENOME_VERSIONS, extend
from src.walls.routes import load, problems
from src.body.limbs import limb_specs
from src.walls.routes import from_dict
from src.ga.stages import stage_routes
from src.ga.evolution import evolve, evolve_islands, evolve_qd
from src.sim.episode import evaluate, evaluate_flow, evaluate_qd, evaluate_staged, run_episode
from src.video.render import write_progression

def main():
    here = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((here / "config.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=3, choices=[v for v in GENOME_LENGTH if v >= 3])
    ap.add_argument("--route", default=str(here / "routes" / "dyno_wall.json"))
    ap.add_argument("--evals", type=int, default=config["ga"]["max_evaluations"])
    ap.add_argument("--forever", action="store_true", help="train until Stop & save")
    ap.add_argument("--output-dir", type=Path, help="where this run keeps checkpoints and final results")
    ap.add_argument("--workers", type=int, default=config["ga"]["workers"])
    ap.add_argument("--seed", type=int, default=config["seed"])
    ap.add_argument("--seed-from", nargs="+", default=[], help="earlier run JSONs whose champions join generation 0")
    ap.add_argument("--mutation-sigma", type=float, help="override ga.mutation_sigma (bigger = more variety)")
    ap.add_argument("--mutation-prob", type=float, help="override ga.mutation_prob")
    ap.add_argument("--stages", type=int, nargs="+", default=[], metavar="K",
                    help="Go-Explore-style: also score each genome resumed after catching jump K (selection only)")
    ap.add_argument("--flow", action="store_true", help="prefer faster climbing with less unsupported one-hand time")
    ap.add_argument("--fastest-finish", action="store_true", help="use FINISH time alone to rank completed climbs")
    ap.add_argument("--stage-weight", type=float, default=0.3, help="most the stages can add (under one jump)")
    ap.add_argument("--stage-seconds", type=float, default=120.0)
    ap.add_argument("--islands", type=int, default=1, help="island model: this many populations (1 = one population)")
    ap.add_argument("--migrate-every", type=int, default=20, help="generations between island migrations")
    ap.add_argument("--resume-after", type=int, metavar="K", help="evolve on the wall resumed after catching jump K")
    ap.add_argument("--qd", action="store_true", help="MAP-Elites archive of (jumps caught, height band) parents")
    ap.add_argument("--all-improvements", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--compact-video", action="store_true", help="save up to three lower-bitrate progression clips")
    args = ap.parse_args()
    args.flow = args.flow or args.fastest_finish
    if args.flow and (args.stages or args.qd or args.resume_after):
        ap.error("--flow requires full-climb selection without stages or QD")

    route = load(Path(args.route))
    if args.resume_after:
        route = from_dict(stage_routes(json.loads(Path(args.route).read_text()), limb_specs(config["body"]),
                                       config["body"]["foot_radius"], [args.resume_after], route["seconds"])[0])
    if invalid := problems(route):
        ap.error(", ".join(invalid))
    ga = dict(config["ga"], max_evaluations=math.inf if args.forever else args.evals)
    if args.forever:
        ga["patience"] = None
    for key in ("mutation_sigma", "mutation_prob"):
        if getattr(args, key) is not None:
            ga[key] = getattr(args, key)
    seeds = [extend(json.loads(Path(path).read_text())["best_genome"], args.version) for path in args.seed_from]
    out = args.output_dir or here / "results" / f"V{args.version}"
    out.mkdir(parents=True, exist_ok=True)
    stop_file = out / "STOP"  # created by the progress page's Stop & save button: finish this generation, then save
    stop_file.unlink(missing_ok=True)

    full_score = partial(evaluate, config, route)
    score, stages = full_score, []
    if args.flow:
        score = partial(evaluate_flow, config, route, fastest_finish=args.fastest_finish)
    if args.stages:
        raw = json.loads(Path(args.route).read_text())
        stages = [from_dict(r) for r in stage_routes(raw, limb_specs(config["body"]), config["body"]["foot_radius"],
                                                     args.stages, args.stage_seconds)]
        score = partial(evaluate_staged, config, route, stages, args.stage_weight)
    replay = lru_cache(maxsize=2)(lambda genome: run_episode(config, route, list(genome)))
    fitness = cache(lambda genome: standard_score(replay(genome), route["checkpoints"], config["fitness"])
                    if args.flow else full_score(list(genome)))
    separate_selection = args.stages or args.flow
    checkpoint = out / f"V{args.version}_{route['name']}_best_so_far.json"  # usable directly with --seed-from

    def report(h):
        # "best" is always the full-climb fitness (the progress pages read it); selection's staged score follows it
        best = fitness(tuple(h["best_genome"])) if separate_selection else h["best_score"]
        extra = f"  staged {h['best_score']:.3f}" if args.stages else ""
        if args.flow:
            run = replay(tuple(h["best_genome"]))
            finish_time = (run["finish"] or {}).get("top_time")
            elapsed = f"{finish_time:.3f}" if finish_time is not None else "N/A"
            extra = f"  flow {h['best_score']:.6f}  finish {elapsed}  one-hand {run['one_hand_seconds']:.2f}"
        extra += f"  cells {h['cells']}" if "cells" in h else ""
        print(f"V{args.version} gen {h['gen']:3d}  best {best:.3f}  evaluations {h['evaluations']}  "
              f"diversity {h['diversity']:.3f}{extra}", flush=True)
        tmp = checkpoint.with_suffix(".tmp")  # write then rename: a stop or crash never leaves half a file
        tmp.write_text(json.dumps({"gen": h["gen"], "best_score": best, "best_genome": h["best_genome"],
                                   "evaluations": h["evaluations"], "version": args.version, "route": route["name"],
                                   "seed": args.seed, "seed_from": args.seed_from}))
        tmp.replace(checkpoint)

    with Pool(args.workers) as pool:
        common = dict(mapper=pool.map, seeds=seeds, on_generation=report, stop=stop_file.exists)
        if args.qd:
            qd = partial(evaluate_qd, config, route, stages, args.stage_weight)
            result = evolve_qd(qd, GENOME_LENGTH[args.version], ga, args.seed, **common)
        elif args.islands > 1:
            result = evolve_islands(score, GENOME_LENGTH[args.version], ga, args.seed, islands=args.islands,
                                    migrate_every=args.migrate_every, **common)
        else:
            result = evolve(score, GENOME_LENGTH[args.version], ga, seed=args.seed, **common)
    if stop_file.exists():
        print(f"stopped early at generation {result['history'][-1]['gen']}: saving the best so far", flush=True)
        stop_file.unlink()

    stem = f"V{args.version}_{route['name']}"
    names = [p.name for p in out.iterdir()]
    video = out / next_version(stem, [n.removesuffix(".json") + ".mp4" if n.endswith(".json") else n for n in names])
    run_path = video.with_suffix(".json")
    winner = replay(tuple(result["best_genome"])) if args.flow else run_episode(config, route, result["best_genome"])
    record = dict(result, version=args.version, genes=[gene.name for gene in GENOME_VERSIONS[args.version]], route=route["name"],
                  seed=args.seed, seed_from=args.seed_from, stages=args.stages, stage_weight=args.stage_weight,
                  qd=args.qd, islands=args.islands, migrate_every=args.migrate_every, full_score=fitness(tuple(result["best_genome"])),
                  config=config, route_snapshot=route, finish=winner["finish"], flow=args.flow,
                  one_hand_seconds=winner["one_hand_seconds"], fastest_finish=args.fastest_finish)
    with run_path.open("x") as file:
        json.dump(record, file, indent=1)
    print(f"run -> {run_path}")

    clips = improved_generations(result["history"])
    if not args.all_improvements:
        clips = spread(clips, 3 if args.compact_video else config["video"]["max_clips"])
    for c in clips:  # replay integrity: the stored genome must reproduce its stored fitness
        again = score(c["best_genome"])
        if again != c["best_score"]:
            raise RuntimeError(f"replay mismatch at generation {c['gen']}: {again} != {c['best_score']}")
    if separate_selection:  # videos show the full-climb fitness, like the log
        clips = [dict(c, best_score=fitness(tuple(c["best_genome"]))) for c in clips]
    if not args.no_video:
        render_config = config
        if args.compact_video:
            render_config = dict(config, video=dict(config["video"], width=720, height=480,
                                 pixels_per_m=127, playback_speed=6, bitrate="450k"))
        write_progression(video, render_config, route, f"V{args.version}", clips,
                          lambda g, on_frame: run_episode(config, route, g, on_frame=on_frame))
        print(f"{len(clips)} clips -> {video}")
