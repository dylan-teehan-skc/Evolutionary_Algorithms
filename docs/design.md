# Rock Climber: Design

A two-dimensional (2D) stickman learns to climb a simulated rock wall to a FINISH hold. One rule shaped every decision: we may change the wall, the fitness function and what the body is able to do, but never which move the climber makes. No route, hold sequence or jump is written by hand, so the genetic algorithm (GA) has to find all of them.

The design answers three research questions:

1. Can the climber choose its own route up a wall with many possible holds?
2. Can it learn a *dyno*, a jump to a hold it cannot reach statically?
3. Can it reach the top of a wall that gets harder with height?

How the code is split into modules is in the [architecture document](ARCHITECTURE.md); this document covers the algorithm.


## 1. Algorithm flow

![The GA loop](diagrams/design-1-ga-loop.png)

A run starts with 30 random climbers and scores each with one simulated climb. Each generation then keeps the 2 best, breeds 28 children and scores them, until the evaluation budget is spent (§5).

![One climb](diagrams/design-2-one-climb.png)

One climb steps the physics 60 times a second. On each tick the controller reads the body, checks whether the climb is over, and moves the joints towards its current move. When a move finishes, a planner rates every possible next move using the climber's genes and picks the best. Naderi et al. split simulated climbing the same way, into "a graph-based highlevel path planner with low-level sampling-based optimization" [1]. The difference is that our planner's preferences are evolved.


## 2. Representation

![The genome](diagrams/design-3-genome.png)

A genome is 36 numbers in [0, 1]. `decode()` in `src/controller/genome.py` maps each gene linearly onto its physical range, for example a preparation time in [0.1, 0.8] s, and the six move weights are rescaled to sum to 1. The genes are preferences, not a route: they weight how the planner scores each possible move, set how the body makes it, and decide whether and how to jump. The route comes out of those preferences and is never stored.

We evolve only the controller of a fixed, hand-designed body. Gallagher et al. did the same for a hexapod and showed "that these controllers are amenable to hardware implementation" [2]. We rejected evolving the controller as a program. Tree-based genetic programming (GP) searches over program shapes as well as numbers, and every evaluation costs seconds of physics. Grammatical evolution (GE) [3] maps a string of integer codons through a grammar, so one small change early in the genome can rewrite the whole program. A binary encoding was rejected too, because every setting is continuous: "the real-coding approach seems particularly natural when tackling optimization problems of parameters with variables in continuous domains" [4].

Three details follow from this choice:

- **One scale for every gene.** Genes in metres, seconds, radians and gains all live on [0, 1], so one mutation size, σ = 0.1, means 10% of the range for every gene.
- **How to choose, not which poses.** The genome stays the same length whatever the wall, unlike the fixed pose cycle of our Assignment 01 ladder climber.
- **Four genes for the last jump only.** That dyno goes up and to the left from a different pose, and the settings that suited the first two left the climber about 5 cm short.


## 3. Fitness

![Fitness](diagrams/design-4-fitness.png)

Fitness is worked out after the climb, from its recorded trace (`src/ga/fitness.py`). Whole points come from milestones, and small fractional terms give a gradient between them.

| Term | Points | Why |
|---|---|---|
| Verified checkpoint | 1 each | The main measure of progress. It counts only if the torso stays in the checkpoint for 0.25 s, supported by a hand, below 0.3 m/s, and in order |
| Jump caught | 1 each | Research question 2. A catch always beats a near miss of the same jump |
| FINISH | 2 | Reaching the top |
| Partial progress | up to 0.8 | Without it, most early climbers share the same whole-number score and selection has nothing to work with |
| Quality | up to 0.19 | Breaks ties towards low motor work, few broken grips and early success |
| Speed | up to 0.5 | The same climb done faster scores more |
| Jump shaping | up to 0.3 | Credit for rising after a catch and for nearly catching the next jump |

The fractional terms are reward shaping, which has a known risk: Ng et al. show that "some well-known bugs in reward shaping procedures are shown to arise from non-potential-based rewards" [5], and ours are not potential-based. We meant them to stay below one milestone, but their maxima add up to 1.79. In the common case this does not matter, and a test checks that a slow climb with one more checkpoint beats a fast one without it. In the rare case, a climber that reaches the next checkpoint too fast to verify it collects almost all the partial-progress credit and can outscore a climber with one more verified checkpoint.

Evolution also exploits any gap between the fitness function and what we meant. Lehman et al. collect many cases where "digital evolution often acts to fulfill the letter of the law (i.e. the fitness function)" [6]. So progress is measured on the torso rather than a hand, checkpoints must be held, supported and slow, grips attach only within 4 cm and below a maximum hand speed, and motor torque and speed are capped. A climb whose physics stops returning finite numbers scores 0, and every saved champion is replayed and must reproduce its score exactly.


## 4. Operators

![GA operators](diagrams/design-5-operators.png)

Each operator is one file in `src/ga/`, with the generation loop in `evolution.py`.

- **Selection** is a tournament of 3. Tournament size sets the selection pressure directly: "the more competitors, the higher the resulting selection pressure" [7].
- **Crossover** draws a weight w ~ U(0, 1) for each gene; one child gets w·a + (1 − w)·b and the other its mirror.
- **Elitism** means "making sure that the best performing chromosome always survives intact from one generation" to the next [4]. The simulation is deterministic, so elites keep their scores and are never simulated again, and a score cache does the same for any repeated genome.
- **MAP-Elites archive** (optional, `--qd`). On the wall, runs stalled before the first dyno: the population converged on safe static climbers and lost the ones that set up a jump but missed it, which are the stepping stones a dyno needs. The archive keeps the best climber "at each point in a low-dimensional" behaviour space [8], here one cell per pair of jumps caught and 0.2 m height band, and half of all parents come from it.


## 5. Termination

A run stops when the evaluation budget is spent. Only new genomes count, so the budget is used exactly. Two optional stops exist: a number of generations without a new best (`max_generations_without_gain`, off by default), and a `STOP` file, which is the only stop under `--forever`. On the BBOB benchmark the GA also stops at COCO's final target, f − f_opt ≤ 10⁻⁸ [9]. We use a budget rather than a fitness target because the best possible climbing score is not known, and a fixed budget makes runs comparable with each other and with the baselines.


## 6. Parameter settings

![Parameter settings](diagrams/design-6-parameters.png)

The settings are the ones from Assignment 01. We then varied each one on BBOB [9]; the full results are in §4–5 of the [test report](test_report.md).

| Parameter | What BBOB showed |
|---|---|
| Population 30 | 10 is better on smooth functions; 100 is better only on the hardest problem (f15, 40D) |
| Tournament 3 | 2 is worse or equal everywhere; 5 is better on smooth functions and equal on f15 |
| Mutation chance 0.15 | The most sensitive setting. 0.05 is much better on smooth functions but worse on f15, 10D; 0.5 is worse everywhere |
| Mutation size 0.1 | Smaller converges more finely but fails on multimodal functions; 0.2 is worse almost everywhere |
| 2 elites | Without elitism the GA is significantly worse on all 8 problems |

The settings sit at the exploratory end of the range. That costs performance on smooth functions but suits the climber's deceptive landscape, and restarting a stalled climber run with σ = 0.25 and 0.18 beat the old best within 38 generations. Training uses 5,000 evaluations, about 167 generations or 40 minutes on 8 cores; benchmark runs use 1,000.


## 7. Changes since Assignment 01

The method is the same: a fixed body, an evolved controller, a real-coded GA with the same operators and settings, and a fitness function that only counts verified progress. The task and the controller changed.

| Change | Why |
|---|---|
| Ladder replaced by a graded wall: 79 holds, 14 checkpoints, 3 dynos, FINISH | A ladder has one route, so there is nothing to decide |
| Four-phase pose controller replaced by a move-choice planner with inverse kinematics | A fixed cycle cannot choose between holds |
| 23 / 50 genes replaced by 36, including jump and last-jump genes | The dynos need jumps, and one jump setting could not serve all three |
| Fitness extended with jumps, FINISH and fractional terms | The same rule (held, supported, in order), with a gradient towards the dynos |
| Optional MAP-Elites archive | Runs lost the stepping stones that dynos need |
| Legs used for support and push | Unloads the hands and drives jumps |
| One file per operator; benchmarks in `benchmarks/` | Easier to read and test, with identical results on 5 seeds |
| BBOB benchmarking against random search and a hill climber | The climber has no published results to compare with |


## 8. Tools

| Tool | Version | Why |
|---|---|---|
| Python | 3.14.7 (3.12 or later) | Mature physics, numeric and plotting libraries; the time is spent in the physics, not the GA |
| Pymunk | 7.3.1 | 2D rigid bodies, joints and motors, "built on top of Munk2D, a fork of the very capable 2D physics library Chipmunk2D" [10] |
| pygame-ce | 2.5.8 | Replay videos only; never used in scoring [11] |
| NumPy, SciPy, Matplotlib | 2.5.5, 1.18.1, 3.11.2 | Arrays [12], the Wilcoxon rank-sum test [13] and plots [14], in the benchmarks only |
| coco-experiment, cocopp | 2.8.4, 2.9.4 | The official BBOB tools and archive reader [9] |
| uv | locked by `uv.lock` | Installs the exact versions [15] |

No evolutionary computation framework is used; every operator is our own code.


## References

[1] K. Naderi, J. Rajamäki, and P. Hämäläinen, "Discovering and synthesizing humanoid climbing movements," *ACM Transactions on Graphics*, vol. 36, no. 4, Art. 43, 2017, doi: 10.1145/3072959.3073707.

[2] J. C. Gallagher, R. D. Beer, K. S. Espenschied, and R. D. Quinn, "Application of evolved locomotion controllers to a hexapod robot," *Robotics and Autonomous Systems*, vol. 19, no. 1, pp. 95–103, 1996.

[3] C. Ryan, J. J. Collins, and M. O'Neill, "Grammatical evolution: Evolving programs for an arbitrary language," in *Genetic Programming (EuroGP 1998)*, LNCS vol. 1391. Berlin, Germany: Springer, 1998, pp. 83–96.

[4] F. Herrera and M. Lozano, "Two-loop real-coded genetic algorithms with adaptive control of mutation step sizes," *Applied Intelligence*, vol. 13, pp. 187–204, 2000.

[5] A. Y. Ng, D. Harada, and S. Russell, "Policy invariance under reward transformations: Theory and application to reward shaping," in *Proc. 16th Int. Conf. Machine Learning (ICML)*, 1999, pp. 278–287.

[6] J. Lehman *et al.*, "The surprising creativity of digital evolution: A collection of anecdotes from the evolutionary computation and artificial life research communities," *Artificial Life*, vol. 26, no. 2, pp. 274–306, 2020.

[7] B. L. Miller and D. E. Goldberg, "Genetic algorithms, tournament selection, and the effects of noise," *Complex Systems*, vol. 9, no. 3, pp. 193–212, 1995.

[8] J.-B. Mouret and J. Clune, "Illuminating search spaces by mapping elites," arXiv:1504.04909, 2015.

[9] N. Hansen, A. Auger, R. Ros, O. Mersmann, T. Tušar, and D. Brockhoff, "COCO: A platform for comparing continuous optimizers in a black-box setting," *Optimization Methods and Software*, vol. 36, no. 1, pp. 114–144, 2021.

[10] V. Blomqvist, "Pymunk." [Online]. Available: https://www.pymunk.org/en/latest/

[11] pygame-ce contributors, "pygame - Community Edition." [Online]. Available: https://pyga.me/

[12] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.

[13] SciPy developers, "scipy.stats.ranksums," SciPy v1.18.0 Manual. [Online]. Available: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ranksums.html

[14] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Computing in Science & Engineering*, vol. 9, no. 3, pp. 90–95, 2007.

[15] Astral, "uv." [Online]. Available: https://docs.astral.sh/uv/
