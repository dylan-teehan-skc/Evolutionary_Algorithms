"""Compare our BBOB runs with published algorithms from the COCO data archive, at the same evaluation budget.

Every algorithm, ours and published, is read the same way through cocopp: median best f - f_opt over its runs after
`budget` x D evaluations. Run run_bbob.py for ga, random and hill first (it writes benchmarks/saved_runs/bbob/exdata/).

    uv run python -m benchmarks.compare_published                 # markdown table at 1000 x D, our budget
    uv run python -m benchmarks.compare_published --budget 100
"""
import argparse
import os
import warnings

import numpy as np

from benchmarks.common import SAVED_RUNS
from benchmarks.bbob_report import FUNCTIONS

OURS = ["ga", "random", "hill"]
PUBLISHED = {"GA_nicolau": "bbob/2009/GA_nicolau",              # a simple binary GA (Nicolau, GECCO BBOB 2009)
             "RANDOMSEARCH_auger": "bbob/2009/RANDOMSEARCH_auger",  # uniform random search (Auger & Ros 2009)
             "BIPOP-CMA-ES": "bbob/2009/BIPOP-CMA-ES_hansen"}     # state of the art reference (Hansen 2009)


def precision_at(dataset, evaluations):
    """Median best f - f_opt over a dataset's runs after `evaluations` evaluations (funvals: evals, then one column per run)."""
    rows = dataset.funvals[dataset.funvals[:, 0] <= evaluations]
    return float(np.median(rows[-1, 1:])) if len(rows) else float("nan")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", type=int, default=1000, help="evaluations per dimension")
    options = parser.parse_args(argv)
    data = load_datasets()
    print_precision_table(data, options.budget)
    print_run_counts(data)


def load_datasets():
    import cocopp  # slow import, and it downloads archive data on first use
    warnings.filterwarnings("ignore")
    os.chdir(SAVED_RUNS / "bbob")  # cocopp splits names on spaces, so our data goes in as relative paths
    sources = {name: f"exdata/{name}" for name in OURS} | PUBLISHED
    data = {}
    for name, source in sources.items():
        data[name] = {(d.funcId, d.dim): d for d in cocopp.load(source)}
    return data


def print_precision_table(data, budget):
    print(f"Median f - f_opt after {budget} x D evaluations (lower is better)\n")
    print("| function | D | " + " | ".join(data) + " |")
    print("|---|---|" + "---|" * len(data))
    for function in FUNCTIONS:
        for dimension in (10, 40):
            cells = [data[name].get((function, dimension)) for name in data]
            print(f"| f{function} {FUNCTIONS[function]} | {dimension} | " + " | ".join(
                "" if d is None else f"{precision_at(d, budget * dimension):.3g}" for d in cells) + " |")


def print_run_counts(data):
    runs = {name: sorted({d.nbRuns() for d in datasets.values()}) for name, datasets in data.items()}
    print("\nruns per function: " + ", ".join(f"{name} {'/'.join(map(str, n))}" for name, n in runs.items()))


if __name__ == "__main__":
    main()
