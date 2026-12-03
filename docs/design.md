# Design Document: Evolving a Rock-Climbing Stickman

CS6524 Evolutionary Algorithms, Group 8: Dylan Teehan and Edmund Phelan

Companion documents: [test report](test_report.md) · [AI usage declaration](ai_declaration.md) (appendix) · [README](../README.md)

---

## 1. Goal and constraints

**Goal.** A 2D stickman in a physics simulation learns to climb a rock wall to a FINISH hold. Every move it makes is chosen by evolved behaviour.

**The constraint that shapes the whole design:** *we may change the wall, the fitness function and what the body can do, but never which move the climber makes.* No route, sequence of holds or jump is hand-coded. The genetic algorithm (GA) has to find all of them.

**Research questions**
1. Can the climber choose its own route up a wall with many possible holds?
2. Can it learn a *dyno*, a jump to a hold it cannot reach statically?
3. Can it reach the top of a wall that gets harder with height?

**Practical constraints**
- **Evaluation cost.** One fitness evaluation is a full physics climb of up to 420 s simulated time, costing 1 to 5 s of CPU. A run of a few thousand evaluations therefore takes tens of minutes, even in parallel. This drives the population size, the evaluation cache and the choice of benchmarks.
- **No EA frameworks.** Every evolutionary operator is our own code (`src/ga/`).
- **Reproducibility.** A single seeded random generator controls each run. The physics is deterministic, so the same seed and settings always reproduce the same run.

---

## 2. Language and tools

| Choice | Reason |
|---|---|
| **Python 3.13** | Mature physics, numerics and plotting libraries. Fast enough because the cost is in the physics engine (C), not the GA. Both group members know it well. |
| **pymunk 7.3** | A Python binding to the Chipmunk2D physics engine (written in C). Gives rigid bodies, joints, motors and contact handling for the body and the wall. |
| **pygame-ce 2.5** | Renders replay videos only. It is never used in scoring. |
| **numpy, scipy, matplotlib** | Numerics, the Wilcoxon rank-sum test and plots (benchmarks only). |
| **coco-experiment / cocopp 2.8 / 2.9** | The official Python tools for the BBOB benchmark and its published data archive. |
| **multiprocessing** (standard library) | Evaluates a generation's climbers in parallel worker processes. |
| **uv** with `uv.lock` | A locked, reproducible environment: `uv sync` installs the exact versions. |

Exact versions are pinned in `pyproject.toml` / `uv.lock` and listed in the README.

---

## 3. Architecture

### 3.1 Module structure

![Module structure](../rock_climber/design/01_modules.png)

The code is layered so that the evolutionary algorithm knows nothing about climbing, and the climbing logic knows nothing about the physics engine:

| Layer | Folder | Responsibility |
|---|---|---|
| Entry | `src/train.py`, `config.yaml`, `routes/` | Reads settings and the wall, runs the GA, saves the best climber, renders a video |
| **Search (GA)** | `src/ga/` | `initialisation`, `selection`, `crossover`, `mutation`, `fitness` (fitness function, score cache, MAP-Elites archive), `evolution` (the generation loop), `runner` (one or many processes) |
| Simulation | `src/sim/` | `episode` runs one climb tick by tick. `climber` is the pymunk body (8 motors, grips, feet). |
| Pure core | `src/controller/`, `src/body/`, `src/walls/` | The genome and its decoding, the move planner, the controller state machine, limb geometry, inverse kinematics |
| Output | `src/video/` | Replay rendering |
| Benchmarks | `benchmarks/` | Baselines (random search, hill climber) and the benchmark scripts (see the test report) |

**Why this structure.**
- **The GA is problem-independent.** `evolve()` takes any `evaluate(genome) → score` function and a gene count. That is what allowed the *same, unchanged* GA to be benchmarked on BBOB (test report §2).
- **The pure core has no input or output.** The controller and fitness logic are pure functions of their inputs, so they can be unit-tested without running physics. An automated test (`tests/test_import_boundary.py`) fails the build if the GA or controller ever imports pymunk, pygame or a file reader.
- **One file per evolutionary operator.** Each operator can be read, tested and replaced on its own. This follows the structure we planned in our earlier GA and GP work.

> Note: diagram 01 predates the split of `ga/evolution.py` into one file per operator and the move of the fitness function into `ga/`. The table above is the current structure.

### 3.2 Algorithm flow

![The GA loop](../rock_climber/design/02_ga_loop.png)

**Figure: one GA run.** Initialise 30 climbers, score each with one physics climb, then repeat: keep the 2 elites, breed the rest by tournament selection, blend crossover and Gaussian mutation, and score the new children. Stop when the evaluation budget is spent.

![One climb](../rock_climber/design/03_one_climb.png)

**Figure: scoring one climber.** The genome is decoded into a climbing style. Physics runs at 60 Hz. Whenever a move finishes, the planner rates every possible next move using the climber's genes and performs the best one. The recorded trace is scored after the climb.

---

## 4. Representation

![Representation](../rock_climber/design/04_representation.png)

**A genome is 36 real numbers in [0, 1].** `decode()` (`src/controller/genome.py`) maps each gene linearly onto its physical range (`low + g × (high − low)`), for example `prepare_seconds` ∈ [0.1, 0.8] s, `arm_stiffness` ∈ [1, 20] and `right_side_bias` ∈ [−1, 1]. The six move weights are then normalised to sum to 1.

**What the genes encode.** The genes are *preferences and body mechanics*, not a route.
- They weight how the planner scores each candidate move (progress, reach distance, hold strength, support, future options, revisits).
- They control how the body executes a move: torso shift, lean, knee bend, servo stiffness and damping, timings.
- They decide whether and how to jump: willingness, crouch, leg drive, release delay.

At every decision point the planner lists every feasible "limb → hold" move (and every jump), scores each one with the evolved weights, and performs the best. **The route therefore emerges from the genes. It is never written down.**

**Why this representation.**
- **Real-valued, not binary.** Every setting is continuous. Real coding avoids the Hamming cliffs and precision limits of binary encoding and lets crossover produce intermediate values (Eiben and Smith, 2015, ch. 4).
- **A shared [0, 1] scale.** The genes have very different units (metres, seconds, radians, gains). Normalising them means one mutation size, σ = 0.1 ("10% of the gene's range"), suits every gene.
- **Preferences, not joint angles.** In Assignment 01 the ladder genome stored joint poses for a fixed four-phase cycle. A wall with 79 holds has no fixed cycle, so the genome instead encodes how to *choose* and *execute* moves. Its length stays the same whatever the wall.
- **Fixed body, evolved controller.** Following Gallagher et al. (1996), the body is designed by hand and only the controller evolves. This keeps the search space small, compared with co-evolving body and brain as in Sims (1994).
- **Separate genes for the last jump.** One genome drives the whole wall, so jump settings that suit the first two dynos can hurt the last one. The last dyno goes up and to the left from a different pose, and the climber kept missing it by about 5 cm. Four "final jump" genes adjust the jump settings for that dyno only.

---

## 5. Fitness function

![Fitness](../rock_climber/design/05_fitness.png)

Fitness is computed **after** the climb from the recorded trace (`src/ga/fitness.py`):

```
score = verified checkpoints                       (integer, 1 each, 14 on the wall)
      + jumps caught                               (integer, 1 each)
      + 2 for pressing FINISH
      + 0.8  × partial progress toward the next checkpoint      ┐
      + 0.19 × climb quality (low work, few broken grips, early) │ together always < 1
      + up to 0.5 speed credit (checkpoints verified early)      │
      + up to 0.15 for rising after a catch / nearly catching    ┘
```

### 5.1 Design rationale (fitness review)

| Term | Weight | Why |
|---|---|---|
| Verified checkpoint | 1 | The main measure of progress. A checkpoint only counts if the torso holds it for 0.25 s, supported by a grip, moving at most 0.3 m/s, and **in order**. A fling upwards followed by a fall scores nothing. |
| Jump caught | 1 | Dynos are research question 2. A caught jump is a discrete achievement, worth as much as a checkpoint. |
| FINISH | 2 | Reaching the top is the goal. It is worth more than any near miss, so no partial behaviour can outscore finishing (tested: `test_finish_beats_the_best_near_miss`). |
| Partial progress | 0.8 | A gradient towards the next checkpoint before it is reached. Without it, most early climbers score the same integer and selection has nothing to work with. |
| Quality | 0.19 | Breaks ties in favour of efficient climbs (low motor work, few broken grips, early success) among climbers with the same progress. |
| Speed | ≤ 0.5 | The same climb done faster scores more. |
| Shaping | ≤ 0.15 each | Credit for rising after a catch and for nearly catching the next jump (scaled over 0.6 m). This gives the hardest step, the dyno, a gradient. |

**The key invariant:** partial progress, quality, speed and shaping together stay **below 1**. So **one more checkpoint or jump always beats any amount of style** (tested: `test_one_more_checkpoint_late_still_beats_stopping_early_and_fast`). The fractional terms are reward shaping (Ng, Harada and Russell, 1999): they guide the search between integer milestones, but cannot change the ordering of real achievements.

**Guarding against exploits.** Evolution exploits any gap between what is measured and what is meant, including physics-engine glitches (Lehman et al., 2020). The defences:
- progress is measured on the torso, not a hand, so stretching an arm doesn't count;
- checkpoints must be held, supported and slow-moving;
- grips only attach within 4 cm and below a maximum hand speed;
- motor torque and speed are capped;
- non-finite physics ends the run with a score of 0;
- champions are always checked by replaying their stored genome.

---

## 6. Evolutionary operators

![Operators](../rock_climber/design/06_operators.png)

| Step | Implementation | File |
|---|---|---|
| **Initialisation** | Every gene drawn uniformly from [0, 1]. Climbers saved from earlier runs can optionally replace the first random genomes (`--seed-from`). | `initialisation.py` |
| **Selection** | Tournament of size 3: pick 3 at random (with replacement), and the fittest becomes a parent. | `selection.py` |
| **Crossover** | Blend (arithmetic) crossover, always applied. For each gene, w ~ U(0, 1). One child gets w·a + (1−w)·b and the other the mirror. | `crossover.py` |
| **Mutation** | Gaussian. Each gene, with probability 0.15, gets N(0, 0.1) added and is clamped back into [0, 1]. | `mutation.py` |
| **Replacement** | Generational with elitism: the 2 best carry over unchanged, keeping their scores, and children fill the remaining 28 places. | `evolution.py` |
| **Evaluation** | A batch is scored in parallel. A cache means a genome already scored is never simulated again and costs no budget. | `fitness.py`, `runner.py` |

**Optional enhancement: a MAP-Elites archive (`--qd`).** The climber's landscape is deceptive. A climber that sets up a dyno well but fails it scores *below* one that climbs statically and gives up, so the population can lose the stepping stones a jump needs. With `--qd`, every scored climber is offered to an archive with one cell per (jumps caught, 0.2 m band of the highest supported torso height), keeping the best climber per cell (Mouret and Clune, 2015). Half of all parents are then drawn from the archive. This keeps diverse partial solutions breeding.

---

## 7. Termination

A run stops at the first of:
1. **Evaluation budget spent.** The budget counts *unique* evaluations (cached repeats are free). The last generation may be partial, so the budget is spent exactly.
2. **Patience** (optional, `patience` in `config.yaml`, off by default): stop after that many generations without a new best.
3. **Manual stop**: `--forever` ignores the budget and stops when a file named `STOP` appears. The current generation finishes and the best climber is saved.

In the BBOB benchmark the GA also stops if COCO's final target, f − f_opt ≤ 10⁻⁸, is reached.

A budget is used instead of a fitness target because the maximum score is not known in advance (speed and quality credits vary), and a budget makes runs comparable with each other and with the baselines.

---

## 8. Parameter settings and rationale

![Parameters](../rock_climber/design/07_parameters.png)

| Parameter | Value | Rationale | Evidence from benchmarking (test report §4–5) |
|---|---|---|---|
| Genome length | 36 | One gene per controller setting | — |
| Gene range | [0, 1] | One mutation size suits every gene | — |
| Population | 30 | Every climber costs a full physics climb, so a small population gives more generations for the same budget. With 30, the GA beat random search on both ladders in Assignment 01 (median 6.52 vs 3.59). | On BBOB, 10 is better on smooth functions and 100 is better only on the hardest (f15 40D). 30 is a compromise. |
| Budget | 5000 evaluations for training, 1000 for benchmark runs | Training: about 167 generations, around 40 min on 8 cores. Benchmarks: 30 runs per algorithm must fit overnight on a laptop. The best development climber finished within 771 evaluations. | — |
| Selection | Tournament, size 3 | Moderate pressure: the best usually wins, but weaker climbers still breed (Miller and Goldberg, 1995). On OneMax in our earlier work, tournament reached 100/100 where roulette stalled at 99. | Size 2 is worse or the same everywhere. Size 5 is better on smooth functions and the same on f15. |
| Crossover rate | 1.0 | Every child mixes two parents. The elites already protect the best, so nothing is lost. | — |
| Mutation chance | 0.15 per gene | About 5 of the 36 genes change per child: small steps around good climbers | The most sensitive setting: 0.05 is much better on smooth functions and worse on f15 10D. 0.5 is worse everywhere. |
| Mutation size | σ = 0.1 | 10% of a gene's range: a nudge, not a jump. When a run stalled, restarting with 0.25 / 0.18 beat the old best within 38 generations. | Smaller σ is better for fine convergence and worse on multimodal functions. 0.2 is worse almost everywhere. |
| Elites | 2 | The best climber is never lost. The simulation is deterministic, so elites keep their scores without being re-simulated. | Removing elitism is significantly worse on all 8 BBOB problems. |
| Random seed | 42 for training, 0–29 for benchmarks | The same seed and settings always give the same run, so results can be checked | — |

**Overall:** the settings sit at the *exploratory* end of the range. That was chosen deliberately for the climber's deceptive landscape, and it costs performance on smooth functions (test report §4.1).

---

## 9. Links to the literature

| Design choice | Source |
|---|---|
| Fixed, hand-designed body, evolved controller only | Gallagher et al. (1996), evolved controllers for a fixed hexapod; Sims (1994) for the alternative of co-evolving body and brain, which we rejected as too large a search space |
| Fitness built from verified, sustained achievements, with replay checks | Lehman et al. (2020), on evolved agents exploiting misspecified fitness and simulator bugs |
| Fractional shaping terms that cannot override real progress | Ng, Harada and Russell (1999), potential-based reward shaping |
| Real coding, blend crossover, Gaussian mutation | Eiben and Smith (2015), ch. 4 |
| Tournament selection, size 3 | Miller and Goldberg (1995) |
| Elitism | De Jong (1975) |
| MAP-Elites archive for a deceptive landscape | Mouret and Clune (2015) |
| Benchmarking on BBOB, Wilcoxon tests | Hansen et al. (2021); Derrac et al. (2011) (see the test report) |

---

## 10. Changes since the Assignment 01 design

The Assignment 01 presentation proposed a **2D stick figure climbing a ladder**: a fixed body, a hand-designed four-phase state machine (reach right → pull → reach left → pull), and a GA tuning its joint poses, phase timeouts and servo gains (23 genes, later 50 with legs and swing). The GA itself was the one described in §6. The method (fixed body, evolved controller, real-coded GA, anti-exploit fitness) carried over. The task and the controller changed:

| # | Change | Reason |
|---|---|---|
| 1 | **Ladder → graded rock wall** (79 holds, 14 checkpoints, three dynos, a FINISH hold) | A ladder has one obvious route of evenly spaced rungs, so there is no decision for evolution to make. The wall makes route choice, dynos and rising difficulty real problems, i.e. research questions 1–3. |
| 2 | **Four-phase pose controller → move-choice controller.** The genes became preferences that score candidate moves, plus body mechanics; inverse kinematics places the body. | A fixed reach/pull cycle cannot address a wall where any limb could go to any of many holds. Encoding *how to choose* keeps the genome a fixed size and keeps the "evolution decides every move" constraint. |
| 3 | **Genome: 23 / 50 genes → 36 genes**, including jump genes and four last-jump genes | Jump genes were added for dynos. The last-jump genes were added because one jump setting could not serve all three dynos (§4). |
| 4 | **Fitness: verified rungs + 0.5 × partial rise → checkpoints + jumps + FINISH + shaping (§5)** | The same anti-exploit principle (held, supported, in order), extended to jumps and finishing. Shaping terms were added because the dynos created plateaus with no gradient. |
| 5 | **Optional MAP-Elites archive** | Runs stalled before the dynos, because climbers that set up a jump scored below safe static climbers. The archive keeps those stepping stones (§6). |
| 6 | **The legs are now used** (feet push and support) | Needed to unweight hands and to drive jumps |
| 7 | **The GA split into one module per operator; benchmarks moved to `benchmarks/`** | Readability and testability. Verified to give identical results to the old single module on 5 seeds. |
| 8 | **Benchmarking added: BBOB plus random search and hill-climber baselines** | Required for comparison with the literature. The climber has no published results. |

The GA operators and their parameter values (§6, §8) are **unchanged** from Assignment 01.

---

## References

- De Jong, K. A. (1975). *An analysis of the behavior of a class of genetic adaptive systems*. PhD thesis, University of Michigan.
- Derrac, J., García, S., Molina, D. and Herrera, F. (2011). A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms. *Swarm and Evolutionary Computation*, 1(1), 3–18.
- Eiben, A. E. and Smith, J. E. (2015). *Introduction to Evolutionary Computing* (2nd ed.). Springer.
- Gallagher, J. C., Beer, R. D., Espenschied, K. S. and Quinn, R. D. (1996). Application of evolved locomotion controllers to a hexapod robot. *Robotics and Autonomous Systems*, 19(1), 95–103.
- Hansen, N., Auger, A., Ros, R., Mersmann, O., Tušar, T. and Brockhoff, D. (2021). COCO: a platform for comparing continuous optimizers in a black-box setting. *Optimization Methods and Software*, 36(1), 114–144.
- Lehman, J., Clune, J., Misevic, D. et al. (2020). The surprising creativity of digital evolution: a collection of anecdotes from the evolutionary computation and artificial life research communities. *Artificial Life*, 26(2), 274–306.
- Miller, B. L. and Goldberg, D. E. (1995). Genetic algorithms, tournament selection, and the effects of noise. *Complex Systems*, 9(3), 193–212.
- Mouret, J.-B. and Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv:1504.04909*.
- Ng, A. Y., Harada, D. and Russell, S. (1999). Policy invariance under reward transformations: theory and application to reward shaping. *Proceedings of ICML 1999*, 278–287.
- Sims, K. (1994). Evolving virtual creatures. *Proceedings of SIGGRAPH '94*, 15–22.
