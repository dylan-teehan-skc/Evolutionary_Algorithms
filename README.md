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

GA against random search on the dyno wall, 30 seeded runs each with 1000 evaluations. Each seed runs in its own process, finished seeds are skipped, so a stopped run can be restarted, and the seed ranges can be split across machines.

```sh
cd rock_climber
caffeinate -i uv run python benchmark.py --algo ga --seeds 0-29        # results in benchmarks/dyno_wall/ga/
caffeinate -i uv run python benchmark.py --algo random --seeds 0-29    # results in benchmarks/dyno_wall/random/
uv run python benchmark.py --summary   # best/worst/mean/median/std, finish rate, Wilcoxon rank-sum, convergence.png
```

`--jobs` sets how many runs go at once (default: every core). `caffeinate -i` stops a Mac sleeping mid-run.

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
