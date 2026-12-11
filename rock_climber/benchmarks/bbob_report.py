"""Tables and convergence plots for saved BBOB runs."""
import json
import statistics
from itertools import product

import numpy as np

from benchmarks.common import best_so_far

FUNCTIONS = {1: "Sphere", 3: "Rastrigin", 8: "Rosenbrock", 15: "Rastrigin rotated"}
TARGET = 1e-8  # COCO's final target: f - f_opt below this counts as solved


def summarise(out_dir, names):
    names = names or sorted(p.name for p in out_dir.iterdir() if p.is_dir() and p.name != "exdata")
    results = {}
    for name in names:
        for path in (out_dir / name).glob("f*_d*.json"):
            run = json.loads(path.read_text())
            results[run["name"], run["function"], run["dimension"]] = run
    jobs = sorted({(function, dimension) for _, function, dimension in results})
    print_statistics(results, jobs, names)
    if len(names) > 2 and "ga" in names:
        print_sensitivity(results, jobs, names)
    plot_convergence(results, jobs, names, out_dir)


def print_statistics(results, jobs, names):
    from scipy.stats import ranksums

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


def print_sensitivity(results, jobs, names):
    from scipy.stats import ranksums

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



def plot_convergence(results, jobs, names, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
