<p align="center">
  <h1 align="center">Evolving a Rock-Climbing Stickman</h1>
  <p align="center">A genetic algorithm teaches a simulated stickman to climb a rock wall. Every move is evolved; none is scripted.</p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Pymunk-7.3-2E7D32?style=for-the-badge" alt="Pymunk"/>
  <img src="https://img.shields.io/badge/tests-passing-brightgreen?style=for-the-badge" alt="Tests"/>
  <img src="https://img.shields.io/badge/best_climb-19.5_FINISH-orange?style=for-the-badge" alt="Best climb"/>
</p>

<p align="center"><img src="design_docs/figures/film_7.png" width="240" alt="The evolved climber reaching FINISH"/></p>

Watch it learn here:
https://drive.google.com/file/d/1_hujWHAlXw1c9g7GmVu22_kPgMhmrc2h/view?usp=drive_link

## How it works

1. **Physics.** The climber is 9 rigid segments and 8 motors in Pymunk, with human joint limits. Grips rip if overloaded.
2. **Planner.** Sixty times a second it lists every move the body can legally reach.
3. **Genome.** 36 genes in [0, 1] score those moves (height, hold strength, support, next reach) and set timing, crouch and motor gains. The best move is executed.
4. **Fitness.** Checkpoints held still, jumps held, FINISH, plus small terms for partial progress, clean climbing and speed.
5. **GA.** Population 30, tournament of 3, blend crossover, Gaussian mutation, 2 elites.

Genes were added as the walls got harder (V1: 20 genes to V6: 36). Each new gene starts switched off, so the previous best climber replays exactly and can seed the next run.

<p align="center"><img src="design_docs/figures/genome_table.png" width="480" alt="The genome: 36 numbers"/></p>

## Results

The final wall needs three jumps. The evolved climber presses FINISH at 416.98 s of 420 s, with fitness **19.516**.

| Fitness | 8 | 10 | 13 | 16 | 19 |
|---|---|---|---|---|---|
| **Milestone** | straight climb | jump 1 held | jump 2 held | jump 3 held | FINISH |

<p align="center">
  <img src="design_docs/figures/start.png" width="230" alt="Start stance"/>
  <img src="design_docs/figures/wall_labelled.png" width="300" alt="The final wall"/>
</p>

Videos: [first jumps](rock_climber/results/videos/1_first_jumps.mp4) · [jump 2 held, 14.5](rock_climber/results/videos/2_second_jump_held.mp4) · [jump 3 missed by 5.3 cm](rock_climber/results/videos/3_third_jump_near_miss.mp4) · [first full climb, 19.5](rock_climber/results/videos/4_first_full_climb.mp4) · [the whole story](rock_climber/results/videos/learning_to_climb.mp4)

## What's in each folder

**`earlier_work/one_max_ga/`: genetic algorithm on OneMax.** Evolves bitstrings to maximise the number of 1s, with one-point crossover, bit-flip mutation and tournament or roulette selection. `main.py` runs once; `experiment.py` runs 30 seeds and writes summary statistics and CSVs. Run with `uv run earlier_work/one_max_ga/main.py`.

**`earlier_work/symbolic_gp/`: genetic programming for symbolic regression.** Evolves expression trees that fit the points of four Nguyen benchmarks (Uy et al., 2011), with ramped half-and-half initialisation, subtree crossover and grow mutation. Run with `uv run earlier_work/symbolic_gp/main.py`.

**`earlier_work/ladder_climber/`: version 1, the ladder climber.** The first physics climber. A real-coded GA evolves 50 genes, the joint angles of one repeated reach-and-pull routine, for a stickman on a ladder. It held 10 rungs on an even ladder and beat random search, but a fixed routine cannot choose where to go next, which led to `rock_climber`. Its progression video is `earlier_work/ladder_climber/results/ladder_progression.mp4`. Run with `cd earlier_work/ladder_climber && uv run python main.py`.

**`rock_climber/`: version 2, the rock wall (main project).** The same body on a climbing wall, choosing its own holds and jumping when it has to.

```
rock_climber/
  main.py       entry point: train a climber
  config.yaml   body, physics, scoring and GA settings
  src/          ga, controller, body, walls, scoring (pure logic); sim, video (physics and rendering)
  routes/       the final dyno wall
  tools/        wall preview, jump probe, live progress page, climb renderer
  results/      videos/ (the climb, stage by stage) and climbers/ (saved genomes)
  tests/        core tests: GA operators, fitness, genome
```

`design_docs/` holds the architecture diagrams and the figures in this README.

## Run it

```sh
uv sync && cd rock_climber
uv run python -m unittest                                    # tests, under a second
uv run python main.py --version 6 --evals 5000               # train, ~40 min on 8 cores
uv run python tools/render_climber.py results/climbers/final_climber.json finish.mp4
```

<p align="center">CS6524 Evolutionary Algorithms · Group 8 · Dylan Teehan and Edmund Phelan</p>
