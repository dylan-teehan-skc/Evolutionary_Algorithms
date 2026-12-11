<h1 align="center">Evolving a Rock-Climbing Stickman</h1>

<p align="center"><img src="docs/cover_picture.png" width="240" alt="The evolved climber reaching FINISH"/></p>
<p align="center"><b><a href="https://drive.google.com/file/d/1tGlqW66_A8CsD8EAj546DTNFarYcluAG/view?usp=sharing">▶ Watch it learn to climb</a></b></p>

A 2D stickman in a physics simulation learns to climb a rock wall to a FINISH hold. A genetic algorithm (GA) evolves 36 numbers that decide which hold to reach for, how to move the body and when to jump. No move is written by hand.

## How it works

Each climber is a genome of 36 numbers in [0, 1]. The genes are preferences, not a route: they weight which hold to reach for next, set how the body moves, and decide when to jump. The route the climber takes comes out of those preferences.

<p align="center"><img src="docs/diagrams/design-1-ga-loop.png" width="600" alt="The GA loop"/></p>

The GA starts with 30 random climbers and scores each with one climb in the Pymunk physics engine. Each generation keeps the 2 best, picks parents by tournament, blends them, mutates the children and scores them, until the evaluation budget is spent.

Fitness gives 1 point for each checkpoint the climber holds, 1 for each jump it catches and 2 for reaching FINISH. Small extra credit for partial progress, speed and near misses separates climbers with the same whole-number score. The [design document](docs/design.md) explains each choice.

## Install

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```

`uv sync` installs the exact package versions in `uv.lock`, including Pymunk for the physics and pygame-ce for the videos. Videos need no separate ffmpeg install. On a machine without a display, set `SDL_VIDEODRIVER=dummy`.

## Run

From `rock_climber/`:

| To | Run |
|---|---|
| Run the tests | `uv run python -m unittest` |
| Watch our best climber | `uv run python tools/render_climber.py results/climbers/best_climber.json best.mp4` |
| Train a new climber (about 40 min) | `uv run python main.py --evals 5000` |

A training run saves its best climber, the full run and a video of each improvement to `results/training/`. Our best climber reaches FINISH with a fitness of 18.58.

Useful training options:

| Option | What it does |
|---|---|
| `--evals N` | Evaluation budget (number of climbs) |
| `--seed N` | Random seed; the same seed gives the same run |
| `--workers N` | Climbs run in parallel (default 8) |
| `--qd` | Keep a MAP-Elites archive, which helps the climber learn the jumps |
| `--forever` | Ignore the budget; stop by creating a file called `STOP` |
| `--no-video` | Skip rendering the video |

## Settings

All settings are in `rock_climber/config.yaml`, with units in the key names. The GA settings are:

| Setting | Value |
|---|---|
| Population | 30 |
| Elites kept each generation | 2 |
| Tournament size | 3 |
| Chance each gene mutates | 0.15 |
| Mutation size (σ) | 0.1 |
| Seed | 42 |

The file also sets the body (sizes, masses, joint limits, motor strength), the grip rules, when a climb ends, the fitness rules and the video. Changing the body or grip settings changes the problem, so old results no longer compare.

## Benchmarks

We test the GA against random search and a hill climber on two problems: four functions from the BBOB benchmark suite, which have published results to compare against, and the climbing wall itself. Each comparison uses 30 seeded runs. From `rock_climber/`:

| To | Run |
|---|---|
| Run every BBOB comparison (30 to 60 min) | `uv run python -m benchmarks.run_bbob --sweep` |
| Summarise the BBOB results | `uv run python -m benchmarks.run_bbob --summary ga hill random` |
| Run the GA on the wall (repeat with `--algo random`) | `uv run python -m benchmarks.run_climber --algo ga --seeds 0-29` |
| Summarise the wall results | `uv run python -m benchmarks.run_climber --summary` |

The BBOB runs take minutes per configuration. The wall runs take hours, because every evaluation is a full physics climb; each seed runs in its own process and finished seeds are skipped, so a stopped run can be restarted. On a Mac, prefix the command with `caffeinate -ims` so it does not sleep.

In short: the GA beats random search on every problem, a hill climber is better on the easy BBOB functions, and the GA is better on the hardest one, which is the closest to the climbing problem. The full results and the commands for every table are in the [test report](docs/test_report.md).

## Project structure

```
rock_climber/
├── config.yaml              every setting: GA, body, grips, fitness, video
├── routes/
│   └── dyno_wall.json       the wall: holds, start holds, checkpoints, jumps
├── src/
│   ├── train.py             entry point: evolve, save the best climbers, render the video
│   ├── numeric.py           small shared number helpers
│   ├── ga/                  the genetic algorithm (no physics or files)
│   │   ├── initialisation.py    random first population
│   │   ├── selection.py         tournament selection
│   │   ├── crossover.py         blend crossover
│   │   ├── mutation.py          Gaussian mutation
│   │   ├── evolution.py         the generation loop, elites, score cache, MAP-Elites 
│   │   ├── fitness.py           scores one climb
│   │   └── runner.py            runs a search on one process or a worker pool
│   ├── controller/          decides every move (no physics)
│   │   ├── genome.py            the 36 genes and their ranges
│   │   ├── planner.py           picks the next limb, hold and torso position
│   │   ├── move_scoring.py      the features a move is scored on, weighted by the genes
│   │   ├── control.py           runs each move: let go, reach, grip, settle
│   │   ├── motion.py            torso glide, limb aim and joint rates for each tick
│   │   ├── jump.py              crouch, push and catch
│   │   ├── motors.py            joint speed commands
│   │   └── interface.py         what the controller sees and sends
│   ├── body/                limb geometry, grip rules, torso pose search
│   ├── sim/
│   │   ├── episode.py           runs one climb and records it
│   │   └── climber.py           the Pymunk body: the only file that calls the physics
│   ├── walls/routes.py      loads the wall
│   └── video/               picks clips and draws them with pygame
├── benchmarks/              experiment runners and shared settings
│   ├── baselines/           random search and hill climber
│   └── saved_runs/          BBOB and dyno-wall measurements and plots
├── tests/                   unit tests for the GA, fitness, genome and baselines
├── tools/
│   └── render_climber.py    replays a saved climber as a video
└── results/
    ├── climbers/            saved climbers, including best_climber.json
    └── videos/              rendered videos
```


## Documentation

- [Design](docs/design.md): how the GA, the genome and the fitness function work, and why
- [Architecture](docs/ARCHITECTURE.md): how the code is split up and what happens in one training run
- [Test report](docs/test_report.md): benchmark results, and the commands to reproduce them
- [AI usage declaration](docs/ai_declaration.md)
- [Earlier work](earlier_work/): our first GA (OneMax), GP (symbolic regression) and ladder climber
