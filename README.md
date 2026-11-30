<p align="center">
  <h1 align="center">Evolving a Rock-Climbing Stickman</h1>
  <p align="center">A genetic algorithm teaches a stickman to climb a rock wall.<br/>Every move is evolved.</p>
</p>

<p align="center"><img src="design_docs/figures/film_7.png" width="240" alt="The evolved climber reaching FINISH"/></p>
<p align="center"><b><a href="https://drive.google.com/file/d/1_hujWHAlXw1c9g7GmVu22_kPgMhmrc2h/view?usp=drive_link">▶ Watch it learn to climb</a></b></p>

## Quick start

```sh
uv sync && cd rock_climber
uv run python -m unittest                                                            # tests, under 1 s
uv run python tools/render_climber.py results/climbers/final_climber.json finish.mp4  # watch the best climber
uv run python main.py --evals 5000                                                   # train a new one, ~40 min
```

## Overview

**Goal:** a stickman in a physics simulation learns to reach the top of a wall using only evolved behaviour. We may change the wall, the score and what the body can do, but never which move it makes.

**Questions:**
1. Can it choose its own route up a wall?
2. Can it jump to a hold it can't reach (a "dyno")?
3. Can it reach the top of a wall that gets harder with height?

## Two versions

| Version | What it did | What it taught us |
|---|---|---|
| **1: the ladder** (`earlier_work/ladder_climber/`) | 50 genes repeat one routine: reach, pull. Held 10 rungs. | A fixed routine can't choose. Widen the rungs and it fails. |
| **2: the rock wall** (`rock_climber/`) | Same body, real wall. Hands and feet choose their own holds and jump when needed. | Evolution exploits the score: a hold only counts once it is held. |


| Video | What it shows |
|---|---|
| [1_first_jumps](rock_climber/results/videos/1_first_jumps.mp4) | first jumps on a practice wall |
| [2_second_jump_held](rock_climber/results/videos/2_second_jump_held.mp4) | jump 2 held, fitness 14.5 |
| [3_third_jump_near_miss](rock_climber/results/videos/3_third_jump_near_miss.mp4) | jump 3 missed by 5.3 cm |
| [4_first_full_climb](rock_climber/results/videos/4_first_full_climb.mp4) | first full climb, fitness 19.5 |
| [learning_to_climb](rock_climber/results/videos/learning_to_climb.mp4) | the whole story, 6× speed |

## How it works

Each climber is 36 numbers. The GA scores every climber with one physics climb, keeps the 2 best, and breeds the rest.

<p align="center"><img src="rock_climber/design/02_ga_loop.png" width="600" alt="One run of the climber GA"/></p>

During a climb, the physics runs 60 times a second. Each time a move ends, the climber rates every possible move with its genes and does the best one.

<p align="center"><img src="rock_climber/design/03_one_climb.png" width="600" alt="One climb: how one climber is scored"/></p>

Fitness counts progress the climber holds, plus small extras for speed and getting close.

<p align="center"><img src="rock_climber/design/05_fitness.png" width="760" alt="Fitness: one number for a whole climb"/></p>

<p align="center">CS6524 Evolutionary Algorithms · Group 8 · Dylan Teehan and Edmund Phelan</p>
