"""Benchmark the GA against random search and a hill climber on the dyno wall: many seeded runs, then statistics and convergence curves.

Run (each seed is one independent run in its own process; finished seeds are skipped, so it can be restarted):
    uv run python benchmark.py --algo ga --seeds 0-29
    uv run python benchmark.py --algo random --seeds 0-29 --jobs 4
Summarise every run found under --out (stats table, Wilcoxon rank-sum test, convergence.png):
    uv run python benchmark.py --summary
"""
import argparse
import bisect
import json
import os
import statistics
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import yaml

from src.controller.genome import GENES
from src.ga.evolution import evolve
from src.ga.hill_climber import hill_climber
from src.ga.random_search import random_search
from src.ga.runner import run
from src.sim.episode import evaluate, run_episode
from src.train import ROUTE_PATH
from src.walls.routes import load

ROOT = Path(__file__).resolve().parent
SEARCHES = {"ga": evolve, "random": random_search, "hill": hill_climber}


def parse_seeds(text):
    """'0-29' -> 0..29 inclusive; '1,4,7' -> those seeds; the two forms can be mixed: '0-4,10'."""
    seeds = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds += range(int(first), int(last or first) + 1)
    return seeds


def run_seed(algo, evals, out_dir, seed):
    """One seeded run of `algo` with `evals` evaluations, saved as out_dir/algo/seed_NN.json."""
    path = out_dir / algo / f"seed_{seed:02d}.json"
    if path.exists():
        return f"{algo} seed {seed}: already done"
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    route = load(ROUTE_PATH)
    settings = dict(config["ga"], max_evaluations=evals, patience=None)  # always spend the whole budget
    result = run(partial(evaluate, config, route), len(GENES), settings, seed, search=SEARCHES[algo])
    finished = run_episode(config, route, result["best_genome"])["finish"]["top_time"] is not None
    record = {"algo": algo, "seed": seed, "route": route.name, "settings": settings,
              "best_score": result["best_score"], "best_genome": result["best_genome"], "finished": finished,
              "evaluations": result["evaluations"],
              "curve": [[h["evaluations"], h["best_score"]] for h in result["history"]]}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)  # a run killed mid-write never leaves a half file that looks finished
    return f"{algo} seed {seed}: {result['best_score']:.2f}{'  FINISH' if finished else ''}"


def load_runs(out_dir):
    return {algo: [json.loads(p.read_text()) for p in sorted((out_dir / algo).glob("seed_*.json"))]
            for algo in SEARCHES if (out_dir / algo).is_dir()}


def best_so_far(curve, evaluations):
    """Best score a run had after `evaluations` evaluations (its curve is a step function)."""
    i = bisect.bisect_right([e for e, _ in curve], evaluations) - 1
    return curve[max(i, 0)][1]


def summarise(out_dir):
    from scipy.stats import ranksums  # only the summary needs scipy and matplotlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load_runs(out_dir)
    print(f"{'algo':8}{'runs':>5}{'best':>8}{'worst':>8}{'mean':>8}{'median':>8}{'std':>8}{'finish':>8}")
    for algo, records in runs.items():
        scores = [r["best_score"] for r in records]
        print(f"{algo:8}{len(scores):5}{max(scores):8.2f}{min(scores):8.2f}{statistics.mean(scores):8.2f}"
              f"{statistics.median(scores):8.2f}{statistics.stdev(scores) if len(scores) > 1 else 0:8.2f}"
              f"{sum(r['finished'] for r in records) / len(records):8.0%}")
        print(f"{'':8}seeds: {', '.join(str(r['seed']) for r in records)}")
    for other in (algo for algo in runs if algo != "ga"):
        if len(runs.get("ga", [])) > 1 and len(runs[other]) > 1:
            statistic, p = ranksums([r["best_score"] for r in runs["ga"]], [r["best_score"] for r in runs[other]])
            print(f"Wilcoxon rank-sum, ga vs {other}: statistic {statistic:.3f}, p = {p:.3g}")

    figure, axes = plt.subplots(figsize=(8, 5))
    for algo, records in runs.items():
        budget = min(r["evaluations"] for r in records)
        grid = list(range(records[0]["curve"][0][0], budget + 1))
        curves = [[best_so_far(r["curve"], e) for e in grid] for r in records]
        quartiles = [statistics.quantiles(column, n=4) if len(column) > 1 else column * 3 for column in zip(*curves)]
        axes.plot(grid, [q[1] for q in quartiles], label=f"{algo} median ({len(records)} runs)")
        axes.fill_between(grid, [q[0] for q in quartiles], [q[2] for q in quartiles], alpha=0.25)
    axes.set(xlabel="evaluations", ylabel="best fitness so far", title="Dyno wall: median and interquartile range")
    axes.legend()
    figure.savefig(out_dir / "convergence.png", dpi=150, bbox_inches="tight")
    print(f"convergence curves -> {out_dir / 'convergence.png'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=SEARCHES)
    parser.add_argument("--seeds", default="0-29", help="e.g. 0-29, or 0-14, or 3,7,9")
    parser.add_argument("--evals", type=int, default=1000, help="evaluation budget per run")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="runs at once, one process each")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "dyno_wall")
    parser.add_argument("--summary", action="store_true", help="summarise the runs already in --out")
    options = parser.parse_args(argv)
    if options.summary:
        return summarise(options.out)
    if not options.algo:
        parser.error("--algo is required unless --summary is given")
    seeds = parse_seeds(options.seeds)
    with Pool(min(options.jobs, len(seeds))) as pool:
        for line in pool.imap_unordered(partial(run_seed, options.algo, options.evals, options.out), seeds):
            print(line, flush=True)


if __name__ == "__main__":
    assert parse_seeds("0-2,5") == [0, 1, 2, 5] and parse_seeds("7") == [7]
    assert best_so_far([[30, 1.0], [58, 2.0]], 57) == 1.0 and best_so_far([[30, 1.0], [58, 2.0]], 58) == 2.0
    main()
