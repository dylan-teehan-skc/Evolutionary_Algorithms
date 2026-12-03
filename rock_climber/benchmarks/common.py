"""What every benchmark shares: the algorithms being compared, the seed syntax and best-so-far curve lookup."""
import bisect
from pathlib import Path

from benchmarks.hill_climber import hill_climber
from benchmarks.random_search import random_search
from src.ga.evolution import evolve

HERE = Path(__file__).resolve().parent  # benchmarks/: the scripts and their results
PROJECT = HERE.parent                   # rock_climber/: config.yaml, routes/
SEARCHES = {"ga": evolve, "random": random_search, "hill": hill_climber}


def parse_seeds(text):
    """'0-29' -> 0..29 inclusive; '1,4,7' -> those seeds; the two forms can be mixed: '0-4,10'."""
    seeds = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds += range(int(first), int(last or first) + 1)
    return seeds


def best_so_far(curve, evaluations):
    """Best score a run had after `evaluations` evaluations (its curve is a step function)."""
    i = bisect.bisect_right([e for e, _ in curve], evaluations) - 1
    return curve[max(i, 0)][1]


if __name__ == "__main__":
    assert parse_seeds("0-2,5") == [0, 1, 2, 5] and parse_seeds("7") == [7]
    assert best_so_far([[30, 1.0], [58, 2.0]], 57) == 1.0 and best_so_far([[30, 1.0], [58, 2.0]], 58) == 2.0
    print("ok")
