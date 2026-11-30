<p align="center">
  <h1 align="center">Evolving a Rock-Climbing Stickman</h1>
  <p align="center">A genetic algorithm teaches a stickman to climb a rock wall.<br/>Every move is evolved. None is scripted.</p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Pymunk-7.3-2E7D32?style=for-the-badge" alt="Pymunk"/>
  <img src="https://github.com/dylan-teehan-skc/Evolutionary_Algorithms/actions/workflows/tests.yml/badge.svg" alt="Tests"/>
  <img src="https://img.shields.io/badge/best_climb-19.5_FINISH-orange?style=for-the-badge" alt="Best climb"/>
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

## How it works

| Part | How it's modelled |
|---|---|
| Body | 9 rigid segments, 8 motorised joints, in the Pymunk 2D engine |
| Control | 60 decisions a second |
| Joints | human limits, including forearm and shin angles to the torso |
| Hands | grip within 4 cm of a hold, below 1 m/s; rip off if overloaded |
| Feet | stand on a hold's top edge by friction, and can slip |
| Holds | jug 400 N · pinch 300 N · crimp 250 N · sloper 200 N |

**The wall** is built, then proven: holds get harder with height, jumps are placed out of static reach, footholds go under each jump, and a physics probe checks every jump can be caught. 14 checkpoints mark the proven climb.

## EA design

**What we evolve: how to choose, not what to do.** Every control tick the climber:

1. **Looks** at holds, contacts and the load on each limb.
2. **Lists** every move the body can reach.
3. **Scores** each move with the evolved weights.
4. **Makes** the best move, with evolved timing, crouch and gains.

<p align="center"><img src="design_docs/figures/genome_table.png" width="460" alt="The genome: 36 numbers"/></p>

**Genome:** 36 numbers in [0, 1]. Genes were added as walls got harder (20 in V1, 36 in V6). Each new gene starts switched off, so the last best climber still works.

| Operator | Choice |
|---|---|
| Initialisation | 30 random climbers; one slot can hold the best from a previous run |
| Selection | tournament of 3 |
| Crossover | blend: each child gene is a random mix of its parents' |
| Mutation | Gaussian nudge, chance 0.15 per gene, σ 0.1, clipped to [0, 1] |
| Elitism | best 2 copied unchanged |

**Fitness:** `checkpoints held + 0.8 × partial + 0.19 × quality + jumps + 2 × FINISH + speed`. Each term fixed a problem we saw: a checkpoint needs 0.25 s held still, and a jump pays only once the climber is established above it.

## Challenges

| What we saw | What was really wrong | What we did |
|---|---|---|
| Fitness went flat early | the wall had a 0.63 m gap no climber could cross | prove every wall in physics first |
| Stuck at 12.0 whatever the search | catches ripped the instant they landed | a fresh grip gets 50 ms to absorb the catch |
| Inhuman crossed arms | joint limits alone allowed them | limb-to-torso limits |

## Results

The climber reaches FINISH at 416.98 s of 420 s. Fitness: **19.516**.

| Fitness | 8 | 10 | 13 | 16 | 19 |
|---|---|---|---|---|---|
| **Reached** | straight climb | jump 1 held | jump 2 held | jump 3 held | FINISH |

| Video | What it shows |
|---|---|
| [1_first_jumps](rock_climber/results/videos/1_first_jumps.mp4) | first jumps on a practice wall |
| [2_second_jump_held](rock_climber/results/videos/2_second_jump_held.mp4) | jump 2 held, fitness 14.5 |
| [3_third_jump_near_miss](rock_climber/results/videos/3_third_jump_near_miss.mp4) | jump 3 missed by 5.3 cm |
| [4_first_full_climb](rock_climber/results/videos/4_first_full_climb.mp4) | first full climb, fitness 19.5 |
| [learning_to_climb](rock_climber/results/videos/learning_to_climb.mp4) | the whole story, 6× speed |

## Repository

| Folder | What it is |
|---|---|
| `rock_climber/` | **Main project.** `src/` (ga, controller, body, walls, scoring, sim, video), `routes/`, `tools/`, `results/`, `tests/`. Code map: [`ARCHITECTURE.md`](rock_climber/ARCHITECTURE.md) |
| `earlier_work/ladder_climber/` | Version 1 on a ladder. Run: `cd earlier_work/ladder_climber && uv run python main.py` |
| `earlier_work/one_max_ga/` | GA on OneMax. Run: `uv run earlier_work/one_max_ga/main.py` |
| `earlier_work/symbolic_gp/` | GP on Nguyen symbolic regression. Run: `uv run earlier_work/symbolic_gp/main.py` |
| `design_docs/` | Architecture diagrams and README figures |

<p align="center">CS6524 Evolutionary Algorithms · Group 8 · Dylan Teehan and Edmund Phelan</p>
