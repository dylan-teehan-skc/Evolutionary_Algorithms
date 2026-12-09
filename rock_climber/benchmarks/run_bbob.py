"""Benchmark the GA, random search and the hill climber on COCO's BBOB functions (Hansen et al.), an external suite with published results.

Functions (picked to cover the four combinations of modality and separability):
    f1 Sphere (unimodal, separable), f3 Rastrigin (multimodal, separable),
    f8 Rosenbrock (unimodal-ish, non-separable valley), f15 rotated Rastrigin (multimodal, non-separable).
Seed s runs on BBOB instance (s mod 15) + 1, so 30 seeds visit instances 1-15 twice.
The GA maximises -f(x), with genes in [0, 1] mapped linearly onto BBOB's box [-5, 5]^n.

    uv run python -m benchmarks.run_bbob --algo ga                                   # 30 seeds x f1,f3,f8,f15 x 10D,40D
    uv run python -m benchmarks.run_bbob --algo random
    uv run python -m benchmarks.run_bbob --algo hill
    uv run python -m benchmarks.run_bbob --algo ga --set mutation_sigma=0.05 --name ga_sigma0.05    # a parameter variant
    uv run python -m benchmarks.run_bbob --summary                                   # stats, Wilcoxon, convergence curves
    uv run python -m cocopp benchmarks/bbob/exdata/ga benchmarks/bbob/exdata/random   # COCO's own plots

Results: benchmarks/bbob/<name>/f<f>_d<d>.json (our stats) and benchmarks/bbob/exdata/<name>/ (COCO format, not in git, for
cocopp and comparison with the published BBOB data archive).
"""
import argparse
import json
import os
import statistics
from functools import partial
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import cocoex
import numpy as np
import yaml

from benchmarks.common import HERE, PROJECT, SEARCHES, best_so_far, parse_seeds

FUNCTIONS = {1: "Sphere", 3: "Rastrigin", 8: "Rosenbrock", 15: "Rastrigin rotated"}
TARGET = 1e-8  # COCO's final target: f - f_opt below this counts as solved
CURVE_POINTS = 200


def optimum(problem):
    """f_opt of a BBOB problem. cocoex hides it on purpose; _best_value reads it without spending an evaluation."""
    value = problem._best_value
    return value() if callable(value) else value


def parse_value(text):
    return yaml.safe_load(text)  # "0.05" -> 0.05, "3" -> 3, "null" -> None


def run_job(name, algo, settings_overrides, budget_per_dim, seeds, out_dir, job):
    """All seeds of one (function, dimension) for one configuration, logged by a COCO observer."""
    function, dimension = job
    path = out_dir / name / f"f{function}_d{dimension}.json"
    if path.exists():
        return f"{name} f{function} {dimension}D: already done"
    ga_settings = yaml.safe_load((PROJECT / "config.yaml").read_text())["ga"]
    settings = dict(ga_settings, max_evaluations=budget_per_dim * dimension, max_generations_without_gain=None, **settings_overrides)
    suite = cocoex.Suite("bbob", "instances: 1-15", f"dimensions:{dimension} function_indices:{function}")
    # COCO writes to ./exdata/<result_folder> and splits its options on spaces, so give it a relative folder
    os.chdir(out_dir)
    observer = cocoex.Observer("bbob", f"result_folder: {name}/f{function}_d{dimension} algorithm_name: {name}")
    runs = []
    for seed in seeds:
        problem = suite.get_problem_by_function_dimension_instance(function, dimension, seed % 15 + 1)
        problem.observe_with(observer)
        f_opt, low, high = optimum(problem), problem.lower_bounds, problem.upper_bounds

        def evaluate(genome):
            return -problem(low + (high - low) * np.asarray(genome))

        options = {"stop": lambda: problem.final_target_hit} if algo == "ga" else {}  # stop once COCO's target is hit
        result = SEARCHES[algo](evaluate, dimension, settings, seed, **options)
        full = [[h["evaluations"], -h["best_score"] - f_opt] for h in result["history"]]
        # ~200 log-spaced samples of the best-so-far step curve: what the plots read, at a fraction of the size
        points = sorted(set(np.geomspace(full[0][0], full[-1][0], CURVE_POINTS).astype(int)) | {full[-1][0]})
        curve = [[int(e), float(f"{best_so_far(full, e):.4g}")] for e in points]
        runs.append({"seed": seed, "instance": seed % 15 + 1, "precision": full[-1][1],
                     "evaluations": result["evaluations"], "curve": curve})
        problem.free()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "algo": algo, "function": function, "dimension": dimension,
                                "settings": settings, "runs": runs}))
    median = statistics.median(run["precision"] for run in runs)
    return f"{name} f{function} {dimension}D: median f-f_opt {median:.3g}"


def summarise(out_dir, names):
    from scipy.stats import ranksums
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = names or sorted(p.name for p in out_dir.iterdir() if p.is_dir() and p.name != "exdata")
    results = {(r["name"], r["function"], r["dimension"]): r
               for name in names for r in (json.loads(p.read_text()) for p in (out_dir / name).glob("f*_d*.json"))}
    jobs = sorted({(f, d) for _, f, d in results})
    print("| function | D | config | runs | best | worst | mean | median | std | solved | Wilcoxon p vs random |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for function, dimension in jobs:
        baseline = results.get(("random", function, dimension))
        for name in names:
            result = results.get((name, function, dimension))
            if not result:
                continue
            final = [run["precision"] for run in result["runs"]]
            p = (ranksums(final, [run["precision"] for run in baseline["runs"]]).pvalue
                 if baseline and name != "random" else None)
            print(f"| f{function} {FUNCTIONS.get(function, '')} | {dimension} | {name} | {len(final)} | {min(final):.3g} "
                  f"| {max(final):.3g} | {statistics.mean(final):.3g} | {statistics.median(final):.3g} "
                  f"| {statistics.stdev(final):.3g} | {sum(x <= TARGET for x in final)}/{len(final)} "
                  f"| {'' if p is None else f'{p:.3g}'} |")

    if len(names) > 2 and "ga" in names:  # sensitivity view: every configuration against the baseline GA
        print("\nMedian f - f_opt; + better / - worse than the baseline ga (Wilcoxon rank-sum, p < 0.05)\n")
        print("| config | " + " | ".join(f"f{f} {d}D" for f, d in jobs) + " |")
        print("|---" * (len(jobs) + 1) + "|")
        for name in names:
            cells = []
            for function, dimension in jobs:
                result, baseline = results.get((name, function, dimension)), results.get(("ga", function, dimension))
                if not result:
                    cells.append("")
                    continue
                final = [run["precision"] for run in result["runs"]]
                reference = [run["precision"] for run in baseline["runs"]]
                mark = ""
                if name != "ga" and ranksums(final, reference).pvalue < 0.05:
                    mark = " +" if statistics.median(final) < statistics.median(reference) else " -"
                cells.append(f"{statistics.median(final):.3g}{mark}")
            print(f"| {name} | " + " | ".join(cells) + " |")

    dimensions = sorted({d for _, d in jobs})
    functions = sorted({f for f, _ in jobs})
    figure, axes = plt.subplots(len(dimensions), len(functions), figsize=(4 * len(functions), 3.4 * len(dimensions)),
                                squeeze=False)
    for (row, dimension), (column, function) in product(enumerate(dimensions), enumerate(functions)):
        ax = axes[row][column]
        for name in names:
            result = results.get((name, function, dimension))
            if not result:
                continue
            budget = result["settings"]["max_evaluations"]
            grid = np.unique(np.geomspace(dimension, budget, 200).astype(int))
            curves = [[max(best_so_far(run["curve"], e), TARGET) for e in grid] for run in result["runs"]]
            low, median, high = np.percentile(curves, [25, 50, 75], axis=0)
            ax.plot(grid / dimension, median, label=name)
            ax.fill_between(grid / dimension, low, high, alpha=0.2)
        ax.set(xscale="log", yscale="log", title=f"f{function} {FUNCTIONS.get(function, '')}, {dimension}D",
               xlabel="evaluations / D", ylabel="f - f_opt (median, IQR)")
    axes[0][0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(out_dir / "convergence.png", dpi=150)
    print(f"\nconvergence curves -> {out_dir / 'convergence.png'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=SEARCHES)
    parser.add_argument("--name", help="folder name for this configuration (default: the algo)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a ga setting from config.yaml, e.g. --set mutation_sigma=0.05 (repeatable)")
    parser.add_argument("--functions", default="1,3,8,15")
    parser.add_argument("--dimensions", default="10,40")
    parser.add_argument("--seeds", default="0-29")
    parser.add_argument("--budget", type=int, default=1000, help="evaluations per run, times the dimension")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=HERE / "bbob")
    parser.add_argument("--summary", nargs="*", metavar="NAME",
                        help="summarise these configurations (default: all found in --out)")
    options = parser.parse_args(argv)
    if options.summary is not None:
        return summarise(options.out, options.summary)
    if not options.algo:
        parser.error("--algo is required unless --summary is given")
    overrides = {key: parse_value(value) for key, value in (item.split("=", 1) for item in options.set)}
    jobs = list(product(parse_seeds(options.functions), parse_seeds(options.dimensions)))
    options.out = options.out.resolve()
    options.out.mkdir(parents=True, exist_ok=True)
    task = partial(run_job, options.name or options.algo, options.algo, overrides, options.budget,
                   parse_seeds(options.seeds), options.out)
    with Pool(min(options.jobs, len(jobs))) as pool:
        for line in pool.imap_unordered(task, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
