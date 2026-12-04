# Test Report: Evolving a Rock-Climbing Stickman

CS6524 Evolutionary Algorithms, Group 8: Dylan Teehan and Edmund Phelan

This report tests the real-coded genetic algorithm (GA) that evolves the rock-climbing stickman. The same GA code is run, unchanged, on two kinds of problem:

1. **BBOB**, an established external benchmark suite with published results, so that our numbers can be compared with the literature (Sections 3 to 7).
2. **The dyno wall**, the climbing problem the GA was built for (Section 8).

Every number below can be reproduced with the commands in Section 10.

---

## 1. Literature review: how others benchmark evolutionary algorithms

### 1.1 Benchmark problems

Results from a stochastic optimiser only mean something next to results on shared problems. Two families dominate the literature on continuous optimisation:

- **COCO / BBOB** [1], [2]. This is a suite of 24 noiseless functions grouped by property (separable, ill-conditioned, multimodal, weakly structured), defined in 2 to 40 dimensions, with several randomised *instances* of each function. Each instance shifts and rotates the optimum, so an algorithm cannot exploit a known location. COCO keeps a public archive of results for more than 200 algorithms, collected under one shared experimental procedure. That archive is what makes a like-for-like literature comparison possible.
- **The CEC competition suites** (for example [3]). These are similar shifted and rotated functions used in the annual IEEE CEC competitions.

The functions most used across both families are Sphere, Rastrigin and Rosenbrock, together with their rotated versions. They are the canonical tests for convergence speed, escaping local optima and handling dependent variables.

### 1.2 Performance measures

The literature measures performance in two complementary ways:

- **Fixed budget, the CEC style.** Run each algorithm for a fixed number of evaluations, then report the best, worst, mean, median and standard deviation of the final error f − f_opt over many independent runs (CEC uses 25 to 51).
- **Fixed target, the COCO style.** Count the evaluations an algorithm needs to reach each of a ladder of targets f − f_opt ∈ [10², 10⁻⁸]. Results are shown as empirical cumulative distribution functions (ECDFs) of these runtimes [2]. This rewards speed and does not depend on an arbitrary stopping point.

**Statistical testing.** EA results are not normally distributed, often skewed and sometimes bounded, so non-parametric tests are recommended over t-tests. For comparing two algorithms on one problem, the standard choice is the **Wilcoxon rank-sum test** (Mann–Whitney U) [4].

**Baselines.** **Pure random search** is the standard floor [5]. It has its own entry in the BBOB archive, so any algorithm worth reporting must beat it. A **hill climber**, or (1+1) strategy, is a stronger and more informative baseline. It keeps the variation operator but removes the population. Comparing against it isolates what the population and crossover contribute.

### 1.3 How this shaped our test design

| Decision | Reason |
|---|---|
| BBOB as the external benchmark | It has published results under a documented procedure, and the `coco-experiment` / `cocopp` tools log and post-process data in the archive's format. |
| f1 Sphere, f3 Rastrigin, f8 Rosenbrock, f15 rotated Rastrigin | Together they cover the four combinations of {unimodal, multimodal} × {separable, non-separable} (Table 1). |
| 10D and 40D | Two dimensionalities. 40D is the closest BBOB dimension to the climber's 36 genes. |
| Budget of 1000 × D evaluations | Long enough to separate the algorithms, short enough for 30 runs of every configuration on a laptop. The same budget is used for the literature comparison. |
| 30 runs, seeds 0–29 | The spec's minimum, and within the range used in CEC practice. |
| Fixed-budget stats **and** fixed-target ECDFs | Both styles from §1.2, so our results can be read against either part of the literature. |
| Wilcoxon rank-sum, p < 0.05 | The non-parametric test recommended by Derrac et al. [4]. |
| Random search **and** hill climber baselines | The floor, plus a test of what the population and crossover add. |

**Table 1. The four BBOB functions.**

| Function | Modality | Separable? | What it tests |
|---|---|---|---|
| f1 Sphere | unimodal | yes | basic convergence speed |
| f3 Rastrigin | highly multimodal (about 10ᴰ local optima) | yes | escaping local optima when each variable can be fixed on its own |
| f8 Rosenbrock | unimodal (narrow curved valley) | no | following a valley where variables must change together |
| f15 Rastrigin, rotated | highly multimodal | no | escaping local optima when variables interact. This is the closest analogue to the climber, whose genes only work in combination. |

---

## 2. The algorithms under test

All three algorithms search genomes in [0, 1]ᴰ. For BBOB, each gene maps linearly onto BBOB's search box [−5, 5]. All three maximise −f(x).

| | GA (ours) | Hill climber | Random search |
|---|---|---|---|
| Code | `src/ga/` | `benchmarks/hill_climber.py` | `benchmarks/random_search.py` |
| Population | 30, generational, 2 elites | 1 | none |
| Selection | tournament, size 3 | child replaces parent if not worse | keep the best seen |
| Crossover | blend: a random weight per gene, two mirrored children | none | none |
| Mutation | Gaussian, p = 0.15 per gene, σ = 0.1, clamped to [0, 1] | the same operator (a child identical to its parent is redrawn) | none: every genome is uniform random |
| Re-evaluation | duplicate genomes are cached and cost no budget | never evaluates a copy | n/a |
| Termination | budget spent, or COCO's final target (10⁻⁸) reached | budget spent | budget spent |

The GA settings come from `config.yaml` and were chosen for the climber, not tuned for BBOB. The hill climber uses the GA's own mutation operator, so the only differences between the two are the population, selection and crossover. **For a given seed, the GA and random search start from the same first 30 genomes**, so neither gets a luckier start.

**Seeds and instances.** Run *s* (s = 0…29) uses random seed *s* on BBOB instance (s mod 15) + 1. That covers the 15 standard instances of the 2009 archive twice each.

---

## 3. Results: GA against both baselines

**Table 2. Final error f − f_opt after 1000 × D evaluations, 30 runs each (lower is better).** "p vs random" is the Wilcoxon rank-sum p-value.

| Function | D | Algorithm | Best | Worst | Mean | Median | Std | Solved (≤10⁻⁸) | p vs random |
|---|---|---|---|---|---|---|---|---|---|
| f1 Sphere | 10 | **GA** | 5.47e-4 | 2.98e-3 | 1.06e-3 | 1.06e-3 | 4.44e-4 | 0/30 | 2.9e-11 |
| | | Hill | 2.63e-5 | 5.44e-4 | 1.87e-4 | **1.76e-4** | 1.19e-4 | 0/30 | 2.9e-11 |
| | | Random | 8.09 | 19.5 | 13.5 | 13.5 | 3.09 | 0/30 | |
| f1 Sphere | 40 | **GA** | 0.564 | 1.37 | 0.971 | 0.969 | 0.188 | 0/30 | 2.9e-11 |
| | | Hill | 0.0761 | 0.259 | 0.177 | **0.198** | 0.0509 | 0/30 | 2.9e-11 |
| | | Random | 156 | 246 | 203 | 207 | 21.9 | 0/30 | |
| f3 Rastrigin | 10 | **GA** | 1.05 | 7.72 | 4.03 | 3.91 | 1.73 | 0/30 | 2.9e-11 |
| | | Hill | 0.0231 | 0.403 | 0.136 | **0.117** | 0.0913 | 0/30 | 2.9e-11 |
| | | Random | 97.8 | 153 | 128 | 130 | 15.8 | 0/30 | |
| f3 Rastrigin | 40 | **GA** | 141 | 230 | 185 | 188 | 24.8 | 0/30 | 2.9e-11 |
| | | Hill | 27.3 | 52.1 | 38.4 | **37.5** | 5.52 | 0/30 | 2.9e-11 |
| | | Random | 964 | 1450 | 1210 | 1220 | 115 | 0/30 | |
| f8 Rosenbrock | 10 | **GA** | 0.719 | 60.3 | 10.6 | 7.72 | 11.7 | 0/30 | 2.9e-11 |
| | | Hill | 0.252 | 12.8 | 3.62 | **3.18** | 3.07 | 0/30 | 2.9e-11 |
| | | Random | 189 | 4830 | 2510 | 2410 | 1350 | 0/30 | |
| f8 Rosenbrock | 40 | **GA** | 112 | 248 | 176 | 171 | 31.5 | 0/30 | 2.9e-11 |
| | | Hill | 59.9 | 262 | 143 | **147** | 41.9 | 0/30 | 2.9e-11 |
| | | Random | 1.17e5 | 2.61e5 | 2.02e5 | 2.00e5 | 3.15e4 | 0/30 | |
| f15 Rastrigin rot. | 10 | **GA** | 9.2 | 41.6 | 22.7 | **21.2** | 8.26 | 0/30 | 2.9e-11 |
| | | Hill | 20.3 | 124 | 66.6 | 60.0 | 29.2 | 0/30 | 1.5e-9 |
| | | Random | 97.2 | 160 | 128 | 129 | 16.2 | 0/30 | |
| f15 Rastrigin rot. | 40 | **GA** | 248 | 344 | 292 | **292** | 19.6 | 0/30 | 2.9e-11 |
| | | Hill | 317 | 822 | 512 | 505 | 127 | 0/30 | 2.9e-11 |
| | | Random | 1110 | 1540 | 1290 | 1280 | 115 | 0/30 | |

GA against hill climber, Wilcoxon rank-sum: the hill climber is significantly better (p < 0.05) on f1, f3 and f8 in both dimensions. The GA is significantly better on f15 in both dimensions.

![Convergence on BBOB](figures/bbob_convergence.png)

**Figure 1.** Median best-so-far error against evaluations per dimension, with the interquartile range shaded, for 30 runs.

### 3.1 Analysis

**The GA clearly beats random search.** It is better on all 8 problems with p = 2.9 × 10⁻¹¹, the smallest p-value possible for 30 against 30. That means every GA run beat every random-search run. In 40D the gap is 2 to 3 orders of magnitude. Random search barely improves with the budget (Figure 1), as expected in a space this size. This confirms that selection and variation are doing real work, not just sampling.

**The hill climber beats the GA on the three easier landscapes.** On Sphere, separable Rastrigin and Rosenbrock, the single-genome hill climber reaches errors 1.2 to 33 times lower than the GA. This is the most informative result in the report, and it fits the theory:

- **On unimodal functions (f1, f8)**, every improving step leads towards the optimum. A population of 30 spends about 30 evaluations per generation where a hill climber spends one per step, so for the same budget the hill climber takes about 30 times more steps.
- **Separable Rastrigin (f3)** looks hard, with about 10¹⁰ local optima in 10D, but it is separable. Our mutation changes on average 15% of genes at a time, so it can improve each coordinate largely independently, and a greedy climber does that efficiently. The hill climber even beats BIPOP-CMA-ES on f3 at this budget (Table 4).

**The GA wins on the hardest function, rotated Rastrigin (f15).** This is the one landscape that is both multimodal and non-separable, and the GA's median error is 2.8× lower in 10D and 1.7× lower in 40D. Rotation removes the per-coordinate shortcut, so the hill climber gets stuck in the first deep local optimum it finds: its worst runs are 2.6 to 6× worse than its best. The population keeps several basins alive at once, and blend crossover combines solutions along directions that are not aligned with the axes. The GA's spread is also much smaller (std 8.3 against 29.2 in 10D), so it is more reliable as well as better.

**No algorithm reached the final target of 10⁻⁸** within 1000 × D evaluations, so success rates are 0/30 throughout. Figure 1 shows the GA still improving on f1 when the budget ends. On f8 10D it plateaus after about 100 × D evaluations. Section 6 discusses why.

**What this says about our design.** The population and crossover only pay for themselves on coupled, multimodal landscapes. That is the regime the climber is in: its genes set preferences for moves that only work in combination, and its fitness has deceptive plateaus (§8). The GA was designed for that kind of problem, and on BBOB's closest equivalent (f15) it beats both baselines. On landscapes without those features it pays a real cost, and we report that openly.

---

## 4. Parameter sensitivity

Each key parameter was varied one at a time around the baseline (`config.yaml`), with everything else fixed.

**Table 3. Median f − f_opt for 30 runs.** `+` / `−` means significantly better or worse than the baseline GA (Wilcoxon rank-sum, p < 0.05). No mark means no significant difference.

| Configuration | f1 10D | f1 40D | f3 10D | f3 40D | f8 10D | f8 40D | f15 10D | f15 40D |
|---|---|---|---|---|---|---|---|---|
| **Baseline GA** (σ 0.1, p_m 0.15, pop 30, tourn. 3, 2 elites) | 1.06e-3 | 0.969 | 3.91 | 188 | 7.72 | 171 | 21.2 | 292 |
| σ = 0.02 | 3.8e-5 + | 0.043 + | 20.6 − | 333 − | 7.42 | 97.2 + | 43.9 − | 547 − |
| σ = 0.05 | 2.7e-4 + | 0.252 + | 4.74 | 189 | 7.34 | 124 + | 33.9 − | 306 |
| σ = 0.2 | 3.0e-3 − | 3.87 − | 5.27 − | 223 − | 8.47 − | 587 − | 25.5 | 338 − |
| p_m = 0.05 | 7.6e-7 + | 0.023 + | 4.5e-3 + | 44.6 + | 5.20 + | 96.9 + | 36.0 − | 313 |
| p_m = 0.5 | 0.23 − | 10.2 − | 31.5 − | 347 − | 30.9 − | 1640 − | 40.9 − | 361 − |
| population 10 | 7.3e-5 + | 0.426 + | 0.118 + | 97.6 + | 5.32 + | 152 | 41.1 − | 325 − |
| population 100 | 4.1e-3 − | 1.14 − | 12.6 − | 232 − | 8.87 − | 181 | 28.6 − | 272 + |
| tournament 2 | 5.3e-3 − | 1.39 − | 12.5 − | 219 − | 8.91 − | 251 − | 28.9 − | 301 |
| tournament 5 | 3.7e-5 + | 0.633 + | 0.144 + | 141 + | 6.50 + | 138 | 27.0 | 291 |

### 4.1 Analysis

**One trade-off explains almost every row: exploitation against exploration.** Each setting that makes the GA more greedy and focused helps on f1, f3 and f8:
- a smaller mutation step (σ),
- fewer mutated genes (p_m = 0.05),
- a smaller population,
- stronger selection pressure (tournament 5).

On rotated Rastrigin (f15), the same settings (σ 0.02 and 0.05, p_m 0.05, population 10, tournament 5) are significantly worse in 6 of their 10 cells and never significantly better. The baseline is never the best setting on the easy functions, but on f15 it is equal to or better than every variant except population 100 in 40D. In other words, **the baseline settings sit at the exploratory end of the range**, which is what we chose them for: the climber's deceptive landscape.

- **The mutation rate p_m matters most.** Lowering it to 0.05 gives the biggest gains of any change (f1 10D improves by more than 1000×). Raising it to 0.5 is significantly worse on all 8 problems. At p_m = 0.5, about half the genes change in every child, which destroys most of what selection has kept.
- **The mutation step σ shows a clear optimum that depends on the problem.** σ = 0.02 is best for fine convergence on f1 but cannot jump between Rastrigin's local minima, which are spaced 1 unit apart, i.e. 0.1 in gene units. σ = 0.2 is too coarse everywhere.
- **Population size flips across problems.** A population of 10 is significantly better on 5 problems and worse on both f15 problems. A population of 100 is the only setting that beats the baseline on f15 40D, the hardest problem: more diversity helps when there are many basins.
- **Tournament size 2** (weaker selection) is worse or the same everywhere. Size 5 is better or the same everywhere, so the baseline's size 3 is slightly too weak for BBOB.

**Limitation.** A one-at-a-time sweep cannot detect interactions, for example a smaller σ combined with a larger population. A full factorial design, or an automatic tuner such as irace, would be needed for that, and was beyond our time budget.

---

## 5. Ablation: elitism

The GA's main addition beyond the textbook generational GA is **elitism**: the 2 best genomes are copied unchanged into the next generation. Turning it off (`elites = 0`) gives:

| | f1 10D | f1 40D | f3 10D | f3 40D | f8 10D | f8 40D | f15 10D | f15 40D |
|---|---|---|---|---|---|---|---|---|
| Baseline GA | 1.06e-3 | 0.969 | 3.91 | 188 | 7.72 | 171 | 21.2 | 292 |
| No elitism | 0.187 − | 7.17 − | 59.5 − | 385 − | 37.6 − | 1140 − | 82.9 − | 413 − |

Without elitism, results are **significantly worse on all 8 problems**, by 1.4× to 180×. Without elites, the best genome is lost whenever crossover and mutation fail to reproduce it, so the population drifts away from good regions. With blend crossover pulling children towards the population average, this happens often. Elitism is cheap, costing 2 of 30 slots per generation, and essential to this design.

The GA has a second enhancement used only on the climber: an optional MAP-Elites archive, which feeds parents from a grid of behaviourally distinct climbers [6]. It needs a behaviour descriptor that BBOB functions do not have, so it was not ablated here.

---

## 6. Comparison with published results

We compared against three algorithms from the 2009 BBOB archive, read with `cocopp` at **exactly our budget** (1000 × D evaluations), on the same functions, dimensions and instances (1–15):

- **RANDOMSEARCH_auger:** pure random search [5].
- **GA_nicolau:** a simple genetic algorithm [7].
- **BIPOP-CMA-ES:** a state-of-the-art evolution strategy, included as an upper reference [8].

**Table 4. Median f − f_opt after 1000 × D evaluations.** Our columns: 30 runs. Archive columns: 15 runs.

| Function | D | **Our GA** | Our hill | Our random | GA_nicolau | RANDOMSEARCH_auger | BIPOP-CMA-ES |
|---|---|---|---|---|---|---|---|
| f1 Sphere | 10 | **1.06e-3** | 1.76e-4 | 13.5 | 7.63 | 14.5 | 5.4e-9 |
| f1 Sphere | 40 | **0.969** | 0.198 | 207 | 83.8 | 205 | 5.7e-9 |
| f3 Rastrigin | 10 | **3.91** | 0.117 | 130 | 106 | 128 | 7.96 |
| f3 Rastrigin | 40 | **188** | 37.5 | 1220 | 727 | 1270 | 41.8 |
| f8 Rosenbrock | 10 | **7.72** | 3.18 | 2410 | 1640 | 2630 | 6.1e-9 |
| f8 Rosenbrock | 40 | **171** | 147 | 2.0e5 | 5.92e4 | 2.33e5 | 15.4 |
| f15 Rastrigin rot. | 10 | **21.2** | 60.0 | 129 | 110 | 135 | 6.96 |
| f15 Rastrigin rot. | 40 | **292** | 505 | 1280 | 747 | 1250 | 35.8 |

The per-function ECDFs produced by `cocopp` are in `docs/figures/ecdf_f*.png`. Figure 2 shows f15 in 10D.

![ECDF f15 10D](figures/ecdf_f015_10D.png)

**Figure 2.** COCO ECDF for f15 in 10D: the fraction of the 51 targets reached against log₁₀(evaluations / D). Our budget ends at x = 3.

### 6.1 Analysis

1. **Validation of our experimental setup.** Our random search matches the published random search closely on every row: 13.5 against 14.5, 207 against 205, 1220 against 1270, and so on. Two independent implementations agreeing like this confirms that our instance handling, the [0, 1] → [−5, 5] mapping and the f − f_opt calculation are all correct.
2. **At this budget, our GA is ahead of GA_nicolau on all 8 problems**, by between 2.5× (f15 40D) and 7000× (f1 10D).
3. **BIPOP-CMA-ES is far ahead on every non-separable problem.** It solves f1 and f8 10D to 10⁻⁸, and on f15 its error is 3 to 8× lower than ours. It learns the problem's covariance structure, i.e. which variables should change together, which a GA with per-gene mutation and blend crossover cannot do. On **separable Rastrigin (f3)**, however, our GA (10D) and hill climber (both dimensions) beat BIPOP-CMA-ES at this budget. Coordinate-wise operators are ideally suited to separable problems.

### 6.2 Limits of the comparison

- **Budget mismatch with GA_nicolau.** That GA was run with budgets of up to 10⁵ × D evaluations and is designed for long runs. Figure 2 shows it overtaking our GA on f15 after about 10⁴ × D. Our 1000 × D catches it early in its run, so "ahead at 1000 × D" does **not** mean "a better GA". It means our GA converges faster, which is the property we designed for, given how expensive climber evaluations are.
- **Number of runs.** The archive data has 1 run per instance (15 runs). Ours has 2 per instance (30 runs). Medians are comparable, but we did not run significance tests against archive data.
- **Termination.** Archive algorithms may restart (BIPOP-CMA-ES does). Ours never restarts within the budget.
- **Representation.** Our genome lives in [0, 1] and is clamped at the bounds. BBOB optima lie inside [−4, 4], so the clamping does not exclude the optimum. Algorithms that search unbounded are not affected by clamping at all.

---

## 7. Where the design falls short, and why

- **Arithmetic (blend) crossover contracts the population.** Every child is a convex combination of its parents, so it lies on the segment between them. The population's spread can only shrink through crossover, and only mutation can restore it. This fits the GA stalling on Rosenbrock (Figure 1, f8 10D) and its sensitivity to σ. Operators that can sample outside the parents' range, such as **BLX-α** [9] or **SBX** [10], are the standard fix, and the first change we would make.
- **Mutation is axis-aligned and isotropic.** Gaussian noise on individual genes cannot adapt its shape to a rotated or ill-conditioned landscape. That is where CMA-ES wins (§6.1). Self-adaptive step sizes would be a cheaper middle ground.
- **The parameters are a compromise.** They were set for the climber's deceptive landscape. §4 shows they cost a lot on smooth landscapes. No single setting wins everywhere, consistent with the No Free Lunch theorem [11].

---

## 8. The dyno wall (the target problem)

**Setup.** Each evaluation is one simulated climb of up to 420 s, ending early if the climber falls or stalls (pymunk physics, 60 Hz control). Fitness counts verified checkpoints, jumps caught and +2 for pressing FINISH, plus partial-progress, quality, speed and shaping terms that together stay below 1, so one more checkpoint always wins (see the design document). A run counts as a **success** if its best climber presses FINISH. Each evaluation takes 1 to 5 seconds of CPU, so the sensitivity analysis (§4) was done on BBOB, which is about 10⁴ times cheaper per evaluation. A climber sweep was not possible in the time available.

**Table 5. Best fitness after 1000 climbs, 30 runs (seeds 0–29), higher is better.** Both algorithms use the settings in §2 and start each seed from the same first 30 genomes. No seeding, restarts or archive.

| Algorithm | Best | Worst | Mean | Median | Std | FINISH rate | p vs GA | Â₁₂ (GA vs this) |
|---|---|---|---|---|---|---|---|---|
| **GA** | **11.97** | **7.28** | **10.06** | **11.36** | 1.80 | 0/30 | | |
| Random search | 11.40 | 7.24 | 7.57 | 7.29 | 0.89 | 0/30 | 2.1e-8 | 0.92 |

*p: two-sided Wilcoxon rank-sum test. Â₁₂: Vargha–Delaney effect size [12], the probability that a random GA run beats a random random-search run (0.5 = no difference; above 0.71 is a large effect). The hill climber was not run on the wall in the time available.*

![Convergence on the dyno wall](figures/dyno_wall_convergence.png)

**Figure 3.** Best fitness so far against climbs used, median and interquartile range over 30 runs.

**The GA clearly beats random search on the target problem** (p = 2.1×10⁻⁸, Â₁₂ = 0.92). The two are level for the first 30 climbs, since they start from the same genomes, and random search then flattens out at about 7.3 within 100 climbs. The GA's median keeps climbing in steps, each one a new milestone reached, and it is still rising at 1000 climbs.

**The scores fall into three groups, one per milestone** (8 = straight section finished, 10 = first jump held; see the design document):

| Furthest milestone reached | GA | Random search |
|---|---|---|
| Stuck in the straight section (≈ 7.3) | 4 / 30 | 27 / 30 |
| Straight section done, first jump missed (8.3–9.4) | 9 / 30 | 2 / 30 |
| First jump held (10.5–12.0) | **17 / 30** | 1 / 30 |
| Second jump or FINISH | 0 / 30 | 0 / 30 |

Random search reaches the first jump once in 30 runs. The GA does so in more than half its runs, which shows selection building on stepping stones that blind sampling almost never finds. The wide interquartile band in Figure 3 comes from this split: the median run sits in the top group, the lower quartile in the middle group.

**No run presses FINISH within 1000 climbs.** The second jump (≈ 13) was not reached by either algorithm, so this benchmark shows the GA making real progress on the wall, but not solving it from scratch on this budget.

**Context from development.** The best climber found during development (seed 24, 771 evaluations) scores 18.58 and presses FINISH. Replaying its stored genome reproduces that score exactly. That run is not comparable with Table 5: its first generation was seeded with the champion of an earlier training run (`seed_from` in `results/climbers/best_climber.json`), so it continued a chain of runs. The benchmark measures one plain GA run from random genomes. The gap between 11.97 and 18.58 is what that chain of seeded runs added.

---

## 9. Correctness tests

The repository has **53 unit tests**, run on every push by GitHub Actions (`.github/workflows/tests.yml`). The suite runs in under a second.

| Test file | Tests | What they check |
|---|---|---|
| `tests/ga/test_evolution.py` | 18 | initialisation is in [0, 1]; tournament returns the best contestant; blend children are convex combinations; mutation clamps to [0, 1]; the budget is counted exactly and the last generation may be partial; scored genomes are never re-evaluated; elites survive and the best never drops; patience and stop requests end runs correctly; the same seed gives the same run |
| `tests/ga/test_fitness.py` | 21 | checkpoints need a held, supported window and count in order only; FINISH needs a sustained one-hand grip; each jump caught is worth 1 and FINISH 2 more; a near miss is worth less than a catch; faster climbs score higher, but all speed credit stays under 0.5; one more checkpoint always beats stopping early and fast |
| `tests/controller/test_genome.py` | 5 | genes map linearly onto their ranges; move weights are normalised; a wrong genome length is rejected |
| `tests/benchmarks/test_random_search.py` | 4 | exact budget; the best-so-far never drops and is truly the best seen; determinism per seed; pool and single-process runs are identical |
| `tests/benchmarks/test_hill_climber.py` | 4 | exact budget; never evaluates a copy of its parent; never gets worse; climbs a smooth hill; determinism per seed |
| `tests/test_import_boundary.py` | 1 | the GA core never imports physics, rendering or I/O libraries |

Two further checks were run when the code was restructured. First, splitting the GA into one module per operator gave **identical results** to the original module on 5 seeds, in both plain and archive mode. Second, replaying a stored champion genome reproduces its stored score exactly.

---

## 10. Reproducing these results

Run from `rock_climber/` with Python 3.13.7 and the locked dependencies (`uv sync`). Main versions: numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pymunk 7.3.1, pygame-ce 2.5.8, cocoex 2.8.4, cocopp 2.9.4.

```sh
benchmarks/bbob_sweeps.sh                         # every BBOB configuration in §3-5 (about 30-60 min), then the summary
uv run python -m benchmarks.run_bbob --summary ga hill random   # Table 2 and Figure 1
uv run python -m benchmarks.run_bbob --summary                  # Table 3 (all configurations)
uv run python -m benchmarks.literature                          # Table 4 (downloads archive data on first use)
uv run python -m cocopp -o benchmarks/bbob/ppdata benchmarks/bbob/exdata/ga benchmarks/bbob/exdata/random \
    benchmarks/bbob/exdata/hill bbob/2009/GA_nicolau bbob/2009/RANDOMSEARCH_auger bbob/2009/BIPOP-CMA-ES_hansen
uv run python -m benchmarks.run_climber --algo ga --seeds 0-29  # §8 (likewise --algo random, --algo hill)
uv run python -m benchmarks.run_climber --summary
```

Seeds 0–29 are used throughout. Every run is deterministic for a given seed and configuration.

---

## References

[1] N. Hansen, S. Finck, R. Ros, and A. Auger, "Real-parameter black-box optimization benchmarking 2009: Noiseless functions definitions," INRIA, Res. Rep. RR-6829, 2009.  
[2] N. Hansen, A. Auger, R. Ros, O. Mersmann, T. Tušar, and D. Brockhoff, "COCO: A platform for comparing continuous optimizers in a black-box setting," *Optimization Methods and Software*, vol. 36, no. 1, pp. 114–144, 2021.  
[3] J. J. Liang, B. Y. Qu, and P. N. Suganthan, "Problem definitions and evaluation criteria for the CEC 2014 special session and competition on single objective real-parameter numerical optimization," Zhengzhou Univ. and Nanyang Technological Univ., Tech. Rep., 2013.  
[4] J. Derrac, S. García, D. Molina, and F. Herrera, "A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms," *Swarm and Evolutionary Computation*, vol. 1, no. 1, pp. 3–18, 2011.  
[5] A. Auger and R. Ros, "Benchmarking the pure random search on the BBOB-2009 testbed," in *Proc. GECCO 2009 Companion, Black-Box Optimization Benchmarking Workshop*. ACM, 2009.  
[6] J.-B. Mouret and J. Clune, "Illuminating search spaces by mapping elites," arXiv:1504.04909, 2015.  
[7] M. Nicolau, "Application of a simple binary genetic algorithm to a noiseless testbed benchmark," in *Proc. GECCO 2009 Companion, BBOB Workshop*. ACM, 2009.  
[8] N. Hansen, "Benchmarking a BI-population CMA-ES on the BBOB-2009 function testbed," in *Proc. GECCO 2009 Companion, BBOB Workshop*. ACM, 2009.  
[9] L. J. Eshelman and J. D. Schaffer, "Real-coded genetic algorithms and interval-schemata," in *Foundations of Genetic Algorithms 2*. San Mateo, CA, USA: Morgan Kaufmann, 1993, pp. 187–202.  
[10] K. Deb and R. B. Agrawal, "Simulated binary crossover for continuous search space," *Complex Systems*, vol. 9, no. 2, pp. 115–148, 1995.  
[11] D. H. Wolpert and W. G. Macready, "No free lunch theorems for optimization," *IEEE Transactions on Evolutionary Computation*, vol. 1, no. 1, pp. 67–82, 1997.  
[12] A. Vargha and H. D. Delaney, "A critique and improvement of the CL common language effect size statistics of McGraw and Wong," *Journal of Educational and Behavioral Statistics*, vol. 25, no. 2, pp. 101–132, 2000.  
