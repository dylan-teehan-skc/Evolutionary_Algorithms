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
uv run python -m src.train --evals 5000                                                   # train a new one, ~40 min
```

## Requirements and installation

- **Python 3.13** (tested with 3.13.7) and **[uv](https://docs.astral.sh/uv/)**. `uv sync` creates a virtual environment with the exact versions locked in `uv.lock`.
- Main packages: pymunk 7.3.1 (physics), pygame-ce 2.5.8 (videos), numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pyyaml 6.0.3, coco-experiment 2.8.4 and cocopp 2.9.4 (BBOB). The full list is in `pyproject.toml`.
- Videos need no extra install (`imageio-ffmpeg` ships ffmpeg). On a machine without a display, set `SDL_VIDEODRIVER=dummy`.
- No EA framework is used: every evolutionary operator is in `rock_climber/src/ga/`.

## Project structure

```
rock_climber/
├── config.yaml          GA, physics, fitness and video settings (see Configuration)
├── routes/              the wall: holds, checkpoints, dynos (dyno_wall.json)
├── src/
│   ├── ga/              the GA: initialisation, selection, crossover, mutation, fitness, evolution, runner
│   ├── controller/      the 36-gene genome, move planner, controller state machine, jumps, motors
│   ├── body/            limb geometry, contacts, inverse-kinematics pose search
│   ├── sim/             one climb in pymunk (episode) and the physical body (climber)
│   ├── walls/           route loading
│   ├── video/           replay rendering
│   └── train.py         entry point: evolve a climber, save it, render a video
├── benchmarks/          baselines (random search, hill climber), climber and BBOB benchmarks, results
├── tests/               53 unit tests (run on every push by GitHub Actions)
├── tools/               render_climber.py (replay a saved climber), jump_probe.py
├── design/              design diagrams
└── results/             saved climbers and videos
docs/                    design document, test report, AI usage declaration, figures
earlier_work/            our earlier GA (OneMax), GP (symbolic regression) and ladder-climber code
research_journal/        the research and design journal
```

## Configuration

Everything is set in `rock_climber/config.yaml`. Units are part of each key's name.

| Section | Main keys | Meaning |
|---|---|---|
| `ga` | `population_size` 30, `elites` 2, `tournament_size` 3, `mutation_prob` 0.15, `mutation_sigma` 0.1, `max_evaluations`, `workers`, `patience` | GA settings. `patience: null` means run the whole budget. |
| `seed` | 42 | Random seed for training (`--seed` overrides it) |
| `body`, `contacts`, `episode` | segment sizes and masses, joint limits, motor torques, grip rules, fall and stall limits | The physical model. Changing these changes the problem. |
| `fitness` | checkpoint hold time and speed, work and grip-break limits for the quality credit | Fitness rules (see `docs/design.md` §5) |
| `video` | size, fps, speed-up, clips | Replay videos only. Never affects scores. |

Training options: `uv run python -m src.train --help` (`--evals`, `--seed`, `--workers`, `--forever`, `--seed-from`, `--qd` for the MAP-Elites archive, `--no-video`, `--output-dir`).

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
uv run python -m benchmarks.run_bbob --summary > benchmarks/bbob/summary.md   # stats table, Wilcoxon vs random, convergence.png
# literature comparison (exdata/ is not in git: delete benchmarks/bbob/{ga,random}/ and rerun those two first)
uv run python -m cocopp -o benchmarks/bbob/ppdata benchmarks/bbob/exdata/ga benchmarks/bbob/exdata/random \
    bbob/2009/GA_nicolau bbob/2009/RANDOMSEARCH_auger
```

## Reading the output

**Training** (`python -m src.train`) prints one line per generation:

```
gen  12  best 7.391  evaluations 362  diversity 1.204
```

`best` is the best fitness so far. Its integer part is checkpoints verified + jumps caught (+2 for FINISH), and the fractional part is partial progress and style. `diversity` is the mean distance between genomes, so it falls as the population converges. The output folder (default `results/training/`) gets:
- `dyno_wall_best_so_far.json`, updated every generation;
- `dyno_wall_vN.json`: the full run, with best genome, score, per-generation history, config and what the best climber did;
- `dyno_wall_vN.mp4`: a video of each improvement. Every clip is replayed first and must reproduce its stored score.

Whether the best climber pressed FINISH is recorded under `finish` in the run JSON (`top_time` is set). The saved champion `results/climbers/best_climber.json` scores 18.58 and presses FINISH.

**Benchmarks** write one JSON per run (`benchmarks/dyno_wall/<algo>/seed_NN.json`, `benchmarks/bbob/<config>/f<F>_d<D>.json`). `--summary` turns them into markdown tables and `convergence.png`. For BBOB, lower f − f_opt is better and 0 is the optimum. For the climber, higher fitness is better. A Wilcoxon p below 0.05 means the difference is unlikely to be chance. The test report (`docs/test_report.md`) explains every table.

## Reproducing the results

- Every run is deterministic given its seed and `config.yaml`: one seeded `random.Random` drives the GA, and the physics is deterministic.
- Training: seed 42 (`config.yaml`). The saved champion came from seed 24 (stored in its JSON).
- Benchmarks: seeds 0–29 for every algorithm and configuration. BBOB run *s* uses instance (s mod 15) + 1.
- The exact commands for every table and figure are in `docs/test_report.md` §10.

## Documentation

- [Design document](docs/design.md): architecture, representation, fitness, operators, termination, parameters and why, literature, changes since Assignment 01
- [Test report](docs/test_report.md): literature review, benchmarks, statistics, sensitivity, ablation, comparison with published results, unit tests
- [AI usage declaration](docs/ai_declaration.md)
- [Research journal](research_journal/provenance.md)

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
