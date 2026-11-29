<p align="center">
  <h1 align="center">Evolving a Rock-Climbing Stickman</h1>
  <p align="center">A genetic algorithm teaches a simulated stickman to climb a rock wall. Every move is evolved; none is scripted.</p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Pymunk-7.3-2E7D32?style=for-the-badge" alt="Pymunk"/>
  <img src="https://img.shields.io/badge/tests-62_passing-brightgreen?style=for-the-badge" alt="Tests"/>
  <img src="https://img.shields.io/badge/best_climb-19.5_FINISH-orange?style=for-the-badge" alt="Best climb"/>
</p>

<p align="center"><img src="design_docs/figures/film_7.png" width="240" alt="The evolved climber reaching FINISH"/></p>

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

Videos: [first jumps](rock_ga/results/graded_walls/V3/V3_verified_full_climb.mp4) · [jump 2 held, 14.5](rock_ga/results/V4/V4_dyno_wall_best_14.mp4) · [jump 3 missed by 5.3 cm](rock_ga/results/V5/V5_dyno_wall_d3_near_miss.mp4) · [first full climb, 19.5](rock_ga/results/V6/V6_dyno_wall_finish_19_516.mp4) · [the whole story](rock_ga/results/media/learning_the_dyno_wall_lessons.mp4)

## Benchmarks

One wall run takes about 40 minutes, too slow for 30 runs per method. So the same GA code was run on the BBOB suite (Hansen et al., 2009) through COCO (Hansen et al., 2021), measured in evaluations, not seconds.

**Test 1: baselines.** 10 dimensions, 100,000 evaluations, 30 seeded runs each. Median distance from the optimum (lower is better):

| Problem | GA | Hill climber | Random search |
|---|---|---|---|
| Sphere | **0.000026** | 0.53 | 8.4 |
| Rosenbrock | **6.2** | 59 | 1,310 |
| Rastrigin (rotated) | **25** | 39 | 100 |

All differences are significant (Wilcoxon rank-sum, Holm-corrected, p < 0.001).

**Test 2: published algorithms.** All 24 BBOB problems at 10⁴ × dimension evaluations. Share of targets reached (higher is better):

| | Our GA | (1+1)-ES | Real-coded GA | Simple GA | Random search | CMA-ES |
|---|---|---|---|---|---|---|
| **2-D** | **0.60** | 0.71 | 0.47 | 0.49 | 0.34 | 0.94 |
| **5-D** | **0.41** | 0.38 | 0.31 | 0.27 | 0.12 | 0.82 |

<p align="center"><img src="rock_ga/benchmarking/figures/literature_ecdf.png" alt="Comparison with published BBOB algorithms"/></p>

The GA beats both baselines and both published GAs, and is well behind CMA-ES. Its fixed mutation size stops it fine-tuning to the exact optimum.

## Repository

```
rock_ga/        The rock-climbing GA (main project)
  src/          ga, controller, body, walls, scoring (pure logic); sim, video (physics and rendering)
  tools/        wall preview, jump probe, live progress page, climb renderer
  benchmarking/ BBOB benchmarks and the literature comparison
  results/      saved climbers and one video per stage
  tests/        core tests: GA operators, fitness, genome, benchmarks
real_ga/        Version 1: a 50-gene climber on a ladder
ga/, gp/        Earlier work: GA on OneMax, GP on Nguyen symbolic regression
design_docs/    architecture diagrams and README figures
```

## Run it

```sh
uv sync && cd rock_ga
uv run python -m unittest                                    # tests, under a second
uv run python main.py --version 6 --evals 5000               # train, ~40 min on 8 cores
uv run python tools/render_climber.py results/V6/V6_dyno_wall_finish_19_516.json finish.mp4
uv run python -m benchmarking.run_bbob && uv run python -m benchmarking.analyse
uv run python -m benchmarking.run_coco && uv run python -m benchmarking.compare_literature
```

## References

- Auger, A. (2009). Benchmarking the (1+1) evolution strategy with one-fifth success rule on the BBOB-2009 function testbed. *GECCO '09 Companion*, 2447–2452.
- Auger, A., & Ros, R. (2009). Benchmarking the pure random search on the BBOB-2009 testbed. *GECCO '09 Companion*, 2479–2484.
- Derrac, J., García, S., Molina, D., & Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests... *Swarm and Evolutionary Computation*, 1(1), 3–18.
- Hansen, N. (2009). Benchmarking a BI-population CMA-ES on the BBOB-2009 function testbed. *GECCO '09 Companion*, 2389–2396.
- Hansen, N., Auger, A., Ros, R., Mersmann, O., Tušar, T., & Brockhoff, D. (2021). COCO: A platform for comparing continuous optimizers in a black-box setting. *Optimization Methods and Software*, 36(1), 114–144.
- Hansen, N., Finck, S., Ros, R., & Auger, A. (2009). *Real-parameter black-box optimization benchmarking 2009: Noiseless functions definitions*. INRIA RR-6829.
- Nicolau, M. (2009). Application of a simple binary genetic algorithm to a noiseless testbed benchmark. *GECCO '09 Companion*.
- Tran, T.-D., & Jin, G.-G. (2010). Real-coded genetic algorithm benchmarked on noiseless black-box optimization testbed. *GECCO '10 Companion*, 1731–1738.

<p align="center">CS6524 Evolutionary Algorithms · Group 8 · Dylan Teehan and Edmund Phelan</p>
