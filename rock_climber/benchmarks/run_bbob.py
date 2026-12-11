"""Compare search algorithms on BBOB. Use --sweep to reproduce the report experiments."""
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

from benchmarks.bbob_report import summarise
from benchmarks.common import SAVED_RUNS, PROJECT, SEARCHES, best_so_far, parse_seeds

CURVE_POINTS = 200


def optimum(problem):
    """f_opt of a BBOB problem. cocoex hides it on purpose; _best_value reads it without spending an evaluation."""
    value = problem._best_value
    return value() if callable(value) else value


def parse_value(text):
    return yaml.safe_load(text)  # "0.05" -> 0.05, "3" -> 3, "null" -> None


def score_seed(problem, algo, dimension, settings, seed):
    f_opt, low, high = optimum(problem), problem.lower_bounds, problem.upper_bounds

    def evaluate(genome):
        return -problem(low + (high - low) * np.asarray(genome))

    options = {"stop": lambda: problem.final_target_hit} if algo == "ga" else {}  # stop once COCO's target is hit
    result = SEARCHES[algo](evaluate, dimension, settings, seed, **options)
    full = [[h["evaluations"], -h["best_score"] - f_opt] for h in result["history"]]
    # ~200 log-spaced samples of the best-so-far step curve: what the plots read, at a fraction of the size
    points = sorted(set(np.geomspace(full[0][0], full[-1][0], CURVE_POINTS).astype(int)) | {full[-1][0]})
    curve = [[int(e), float(f"{best_so_far(full, e):.4g}")] for e in points]
    return {"seed": seed, "instance": seed % 15 + 1, "precision": full[-1][1],
                 "evaluations": result["evaluations"], "curve": curve}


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
        runs.append(score_seed(problem, algo, dimension, settings, seed))
        problem.free()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "algo": algo, "function": function, "dimension": dimension,
                                "settings": settings, "runs": runs}))
    median = statistics.median(run["precision"] for run in runs)
    return f"{name} f{function} {dimension}D: median f-f_opt {median:.3g}"


def report_experiments():
    for algorithm in ("ga", "random", "hill"):
        yield algorithm, algorithm, {}
    for setting, prefix, values in [
        ("mutation_sigma", "sigma", [0.02, 0.05, 0.2]),
        ("mutation_prob", "mutprob", [0.05, 0.5]),
        ("population_size", "pop", [10, 100]),
        ("tournament_size", "tourn", [2, 5]),
    ]:
        for value in values:
            yield f"ga_{prefix}{value}", "ga", {setting: value}
    yield "ga_no_elitism", "ga", {"elites": 0}


def parse_options(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--algo", choices=SEARCHES)
    mode.add_argument("--sweep", action="store_true", help="run and summarise every report configuration")
    parser.add_argument("--name", help="folder name for this configuration (default: the algo)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a ga setting from config.yaml, e.g. --set mutation_sigma=0.05 (repeatable)")
    parser.add_argument("--functions", default="1,3,8,15")
    parser.add_argument("--dimensions", default="10,40")
    parser.add_argument("--seeds", default="0-29")
    parser.add_argument("--budget", type=int, default=1000, help="evaluations per run, times the dimension")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=SAVED_RUNS / "bbob")
    mode.add_argument("--summary", nargs="*", metavar="NAME",
                        help="summarise these configurations (default: all found in --out)")
    options = parser.parse_args(argv)
    if options.sweep and (options.name or options.set):
        parser.error("--name and --set apply to a single --algo run")
    return options


def main(argv=None):
    options = parse_options(argv)
    if options.summary is not None:
        return summarise(options.out, options.summary)
    if options.sweep:
        experiments = report_experiments()
    else:
        overrides = dict(item.split("=", 1) for item in options.set)
        settings = {key: parse_value(value) for key, value in overrides.items()}
        experiments = [(options.name or options.algo, options.algo, settings)]
    jobs = list(product(parse_seeds(options.functions), parse_seeds(options.dimensions)))
    options.out = options.out.resolve()
    options.out.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(options.seeds)
    with Pool(min(options.jobs, len(jobs))) as pool:
        for name, algorithm, settings in experiments:
            task = partial(run_job, name, algorithm, settings, options.budget, seeds, options.out)
            for line in pool.imap_unordered(task, jobs):
                print(line, flush=True)
    if options.sweep:
        summarise(options.out, [])


if __name__ == "__main__":
    main()
