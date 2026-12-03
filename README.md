<p align="center">
  <h1 align="center">Evolving a Rock-Climbing Stickman</h1>
  <p align="center">A genetic algorithm teaches a stickman to climb a rock wall.<br/>Every move is evolved.</p>
</p>

<p align="center"><img src="rock_climber/design/cover_picture.png" width="240" alt="The evolved climber reaching FINISH"/></p>
<p align="center"><b><a href="https://drive.google.com/file/d/1_hujWHAlXw1c9g7GmVu22_kPgMhmrc2h/view?usp=drive_link">▶ Watch it learn to climb</a></b></p>
## Quick start

```sh
uv sync && cd rock_climber
uv run python -m unittest                                                            # tests, under 1 s
uv run python tools/render_climber.py results/climbers/best_climber.json best.mp4     # watch the best climber
uv run python main.py --evals 5000                                                   # train a new one, ~40 min
```

## Benchmarks

GA against random search (and optionally a hill climber) on the dyno wall, 30 seeded runs each with 1000 evaluations. Each seed runs in its own process, finished seeds are skipped, so a stopped run can be restarted, and the seed ranges can be split across machines.

```sh
cd rock_climber
caffeinate -ims uv run python -m benchmarks.run_climber --algo ga --seeds 0-29        # results in benchmarks/dyno_wall/ga/
caffeinate -ims uv run python -m benchmarks.run_climber --algo random --seeds 0-29    # results in benchmarks/dyno_wall/random/
caffeinate -ims uv run python -m benchmarks.run_climber --algo hill --seeds 0-29      # optional: hill climber baseline
uv run python -m benchmarks.run_climber --summary   # best/worst/mean/median/std, finish rate, Wilcoxon rank-sum, convergence.png
```

`--jobs` sets how many runs go at once (default: every core). `caffeinate -ims` stops a Mac sleeping mid-run (keep the lid open).

### BBOB (external benchmark, published results)

The same GA, random search and hill climber on four functions from COCO's BBOB suite [Hansen et al.]: f1 Sphere, f3 Rastrigin, f8 Rosenbrock and f15 rotated Rastrigin, in 10D and 40D, with 30 seeds and 1000×D evaluations each. It takes minutes.

```sh
cd rock_climber
uv run python -m benchmarks.run_bbob --algo ga
uv run python -m benchmarks.run_bbob --algo random
uv run python -m benchmarks.run_bbob --algo hill
uv run python -m benchmarks.run_bbob --algo ga --set mutation_sigma=0.05 --name ga_sigma0.05   # one parameter variant
benchmarks/bbob_sweeps.sh                        # every configuration in the report (sensitivity + ablation)
uv run python -m benchmarks.run_bbob --summary            # markdown stats table, Wilcoxon vs random, convergence.png
# literature comparison: our runs next to a published GA and random search from the BBOB data archive
uv run python -m cocopp -o benchmarks/bbob/ppdata benchmarks/bbob/exdata/ga benchmarks/bbob/exdata/random \
    bbob/2009/GA_nicolau bbob/2009/RANDOMSEARCH_auger
```

## Overview

**Goal:** a stickman in a physics simulation learns to reach the top of a wall using only evolved behaviour. We may change the wall, the score and what the body can do, but never which move it makes.

**Questions:**
1. Can it choose its own route up a wall?
2. Can it jump to a hold it can't reach (a "dyno")?
3. Can it reach the top of a wall that gets harder with height?
   
## How it works

Each climber is 36 numbers. The GA scores every climber with one physics climb, keeps the 2 best, and breeds the rest.

<p align="center"><img src="rock_climber/design/02_ga_loop.png" width="600" alt="One run of the climber GA"/></p>

During a climb, the physics runs 60 times a second. Each time a move ends, the climber rates every possible move with its genes and does the best one.

<p align="center"><img src="rock_climber/design/03_one_climb.png" width="600" alt="One climb: how one climber is scored"/></p>

Fitness counts progress the climber holds, plus small extras for speed and getting close.

<p align="center"><img src="rock_climber/design/05_fitness.png" width="760" alt="Fitness: one number for a whole climb"/></p>

<p align="center">CS6524 Evolutionary Algorithms · Group 8 · Dylan Teehan and Edmund Phelan</p>
