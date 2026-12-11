"""Train climbers on the dyno wall: evolve genomes, save the best, and render a video of the improvements.

    uv run python main.py --evals 5000               fixed evaluation budget
    uv run python main.py --forever                  run until a file named STOP appears in the output folder
    uv run python main.py --seed-from a.json b.json  saved climbers join generation 0
    uv run python main.py --qd                       MAP-Elites: half the parents come from the best climber per cell
"""
import argparse
from pathlib import Path

import yaml

from src.train import ROOT, ROUTE_PATH, train
from src.walls.routes import load


def parse_options(config, argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evals", type=int, default=config["ga"]["max_evaluations"], help="evaluation budget")
    parser.add_argument("--forever", action="store_true", help="ignore the budget; stop when STOP appears")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "training")
    parser.add_argument("--workers", type=int, default=config["ga"]["workers"], help="parallel episode processes")
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--seed-from", nargs="+", default=[], help="saved run files whose best genomes join generation 0")
    parser.add_argument("--qd", action="store_true", help="MAP-Elites archive of (jumps caught, height band) parents")
    parser.add_argument("--no-video", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    options = parse_options(config, argv)
    route = load(ROUTE_PATH)
    train(config, route, options)


if __name__ == "__main__":
    main()
