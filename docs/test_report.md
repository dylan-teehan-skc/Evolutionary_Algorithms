# Test Report: Evolving a Rock-Climbing Stickman

The same GA runs on four BBOB functions, which have published results, and on the dyno wall. Commands to reproduce every number are in §10.

**Results in brief**
1. The GA beats random search on all 8 BBOB problems (p = 2.9 × 10⁻¹¹) and on the dyno wall (p = 2.1 × 10⁻⁸, Â₁₂ = 0.92).
2. A hill climber beats the GA on the three easier functions. The GA wins on the hardest one, rotated Rastrigin, which is the closest to the climber.
3. Mutation rate is the most sensitive setting. Removing elitism makes the GA worse on all 8 problems.
4. At our budget, the GA is ahead of the archive's simple GA and far behind BIPOP-CMA-ES.
5. On the wall, 17 of 30 GA runs hold the first jump, against 1 of 30 for random search. No run presses FINISH within 1,000 climbs.

## 1. Literature review

**Benchmarks.** The two common families for continuous optimisation are **COCO/BBOB** [1], [2] and the **CEC competition suites**; Derrac et al. use "the test problems of the CEC'2005 special session on real parameter optimization" to illustrate their tutorial [3]. BBOB has 24 functions in 2 to 40 dimensions, each with randomised *instances* that shift and rotate the optimum. COCO keeps a public archive of published results, all collected under one procedure, which is what makes a like-for-like comparison possible.

**Measures.** CEC reports the final error f − f_opt after a fixed budget (best, worst, mean, median, standard deviation). COCO counts the evaluations needed to reach each target: "runtime is our central performance measure", shown as "empirical cumulative distribution functions of runtimes (runtime ECDFs)" [2]. We report both.

**Statistics.** EA results are often skewed and bounded. Derrac et al. recommend nonparametric tests because of "the lack of the required properties for a proper application of parametric procedures" [3]. We compare two algorithms on one problem at a time, so we use the two-sample **Wilcoxon rank-sum test** from SciPy [4], with p < 0.05.

**Baselines.** Pure random search, with points "sampled uniformly in [−5, 5]^D", is the floor every algorithm must beat [5]. A hill climber is a stronger baseline: it keeps our mutation operator and drops the population, so it shows what the population and crossover add.

## 2. Setup

**Table 1. The four BBOB functions.** Together they cover {unimodal, multimodal} × {separable, non-separable}.

| Function | Type | What it tests |
|---|---|---|
| f1 Sphere | unimodal, separable | convergence speed |
| f3 Rastrigin | multimodal (about 10ᴰ local optima), separable | escaping local optima one variable at a time |
| f8 Rosenbrock | unimodal (curved valley), non-separable | variables that must change together |
| f15 Rastrigin, rotated | multimodal, non-separable | escaping local optima when variables interact; the closest to the climber |

**Algorithms.** All three search [0, 1]ᴰ, mapped linearly onto BBOB's box [−5, 5].
- **GA** (`src/ga/`): population 30, 2 elites, tournament 3, blend crossover, Gaussian mutation (p = 0.15, σ = 0.1). Settings from `config.yaml`, chosen for the climber, not tuned for BBOB. Stops at the budget or at COCO's final target, 10⁻⁸.
- **Hill climber** (`benchmarks/baselines/hill_climber.py`): one genome and the GA's own mutation; the child replaces the parent if not worse.
- **Random search** (`benchmarks/baselines/random_search.py`): every genome uniform random. For each seed it starts from the same 30 genomes as the GA.

**Budget and seeds.** 1000 × D evaluations in 10D and 40D (40D is closest to the climber's 36 genes). 30 runs; run *s* uses seed *s* on instance (s mod 15) + 1, so each of the 15 instances of the 2009 archive is used twice.

## 3. GA against both baselines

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

![Convergence on BBOB](figures/bbob-best-error-over-time.png)

Fig. 1 plots the median best-so-far error against evaluations per dimension, with the interquartile range shaded.

- **GA vs random search.** The GA wins on all 8 problems with p = 2.9 × 10⁻¹¹, the smallest p possible for 30 against 30: every GA run beat every random run. In 40D the gap is 2 to 3 orders of magnitude.
- **GA vs hill climber on f1, f3, f8.** The hill climber is significantly better, by 1.2× to 33×. On unimodal or separable landscapes every improving step helps, and a hill climber takes about 30 steps for each GA generation.
- **GA vs hill climber on f15.** The GA is significantly better: median error 2.8× lower in 10D and 1.7× lower in 40D, with a much smaller spread (std 8.3 against 29.2 in 10D). Rotation removes the per-coordinate shortcut, the hill climber gets stuck in one basin, and the population keeps several alive.
- **No algorithm reached 10⁻⁸**, so every success rate is 0/30.

The population and crossover pay for themselves only on coupled, multimodal landscapes. That is the climber's regime: its genes only work in combination, and its fitness has deceptive plateaus (§8).

## 4. Parameter sensitivity

Each parameter was varied one at a time from the baseline in `config.yaml`.

**Table 3. Median f − f_opt for 30 runs.** `+` / `−`: significantly better / worse than the baseline (Wilcoxon rank-sum, p < 0.05).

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

- **One trade-off explains most rows.** Every greedier setting (smaller σ, p_m = 0.05, population 10, tournament 5) helps on f1, f3 and f8, and is significantly worse in 6 of its 10 cells on f15, never better. The baseline sits at the exploratory end, which is what we chose it for.
- **Mutation rate matters most.** p_m = 0.05 gives the largest gains (f1 10D improves more than 1000×); p_m = 0.5 is worse on all 8 problems.
- **σ has a problem-dependent optimum.** 0.02 converges finely on f1 but cannot jump between Rastrigin's minima, which are 0.1 apart in gene units. 0.2 is too coarse everywhere.
- **Population 100** is the only setting that beats the baseline on f15 40D, the hardest problem.

**Limitation.** A one-at-a-time sweep cannot detect interactions between parameters.

## 5. Ablation: elitism

| | f1 10D | f1 40D | f3 10D | f3 40D | f8 10D | f8 40D | f15 10D | f15 40D |
|---|---|---|---|---|---|---|---|---|
| Baseline GA | 1.06e-3 | 0.969 | 3.91 | 188 | 7.72 | 171 | 21.2 | 292 |
| No elitism | 0.187 − | 7.17 − | 59.5 − | 385 − | 37.6 − | 1140 − | 82.9 − | 413 − |

Without the 2 elites the GA is significantly worse on all 8 problems, by 1.4× to 180×. The best genome is lost whenever crossover and mutation fail to reproduce it, and blend crossover pulls children towards the population average. The optional MAP-Elites archive [6] needs a behaviour descriptor that BBOB functions do not have, so it was not ablated.

## 6. Comparison with published results

From the 2009 BBOB archive, read with `cocopp` at our budget (1000 × D) on the same functions, dimensions and instances: **RANDOMSEARCH_auger** [5], the simple **GA_nicolau** [7], and **BIPOP-CMA-ES** [8] as an upper reference.

**Table 4. Median f − f_opt after 1000 × D evaluations.** Ours: 30 runs. Archive: 15 runs.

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

![ECDF f15 10D](figures/rotated-rastrigin-targets-reached.png)

Fig. 2 shows the fraction of the 51 targets reached against log₁₀(evaluations / D) on f15, 10D. Our budget ends at x = 3.

- **Our setup is correct.** Our random search matches the archive's on every row (13.5 vs 14.5, 207 vs 205, 1220 vs 1270, …).
- **Our GA is ahead of GA_nicolau on all 8 problems**, by 2.5× to 7000×. That GA was designed for budgets up to 10⁵ × D and overtakes ours on f15 after about 10⁴ × D (Fig. 2). So this means ours converges faster, not that it is a better GA.
- **BIPOP-CMA-ES is far ahead on every non-separable problem.** It learns which variables should change together, which per-gene mutation cannot. On separable f3, our hill climber (both dimensions) and GA (10D) beat it at this budget.
- **Limits.** The archive has 15 runs, ours 30, so we compare medians without significance tests. Archive algorithms may restart; ours does not.

## 7. Where the design falls short

- **Blend crossover only contracts the population.** Every child lies between its parents, so only mutation can restore spread. This fits the stall on f8 (Fig. 1). The first fix we would try is a crossover that samples outside the parents: **BLX-α**, which draws each gene "from the interval [Min − I·α, Max + I·α]" [9], or **SBX**, whose "search power is similar to that of the single-point crossover" [10].
- **Mutation is axis-aligned.** It cannot adapt to rotated or ill-conditioned landscapes; that is where CMA-ES wins.
- **The settings are a compromise.** "For any algorithm, any elevated performance over one class of problems is offset by performance over another class" [11].

## 8. The dyno wall

Each evaluation is one simulated climb of up to 420 s, ending early on a fall or stall, and costs 1 to 5 s of CPU. That is why the sensitivity analysis was done on BBOB. Fitness is described in design §3. A run succeeds if its best climber presses FINISH.

**Table 5. Best fitness after 1,000 climbs, 30 runs (seeds 0–29), higher is better.** Both start each seed from the same 30 genomes; no seeding, restarts or archive.

| Algorithm | Best | Worst | Mean | Median | Std | FINISH rate | p vs GA | Â₁₂ (GA vs this) |
|---|---|---|---|---|---|---|---|---|
| **GA** | **11.97** | **7.28** | **10.06** | **11.36** | 1.80 | 0/30 | | |
| Random search | 11.40 | 7.24 | 7.57 | 7.29 | 0.89 | 0/30 | 2.1e-8 | 0.92 |

*p: two-sided Wilcoxon rank-sum. Â₁₂: Vargha–Delaney effect size [12], the chance that a random GA run beats a random random-search run (0.5 = no difference). The hill climber was not run on the wall.*

![Convergence on the dyno wall](figures/climbing-wall-best-fitness-over-time.png)

Fig. 3 plots the best fitness so far against climbs used. Both start level; random search flattens at about 7.3 within 100 climbs, while the GA keeps rising in steps and is still rising at 1,000.

| Furthest milestone reached | GA | Random search |
|---|---|---|
| Stuck in the straight section (≈ 7.3) | 4 / 30 | 27 / 30 |
| Straight section done, first jump missed (8.3–9.4) | 9 / 30 | 2 / 30 |
| First jump held (10.5–12.0) | **17 / 30** | 1 / 30 |
| Second jump or FINISH | 0 / 30 | 0 / 30 |

- **Selection builds on stepping stones.** The GA holds the first jump in more than half its runs; random search does so once. This split is also why Fig. 3's interquartile band is wide.
- **The wall is not solved from scratch in 1,000 climbs.** No run reaches the second jump.
- **Development champion.** The best climber found during development (seed 24, 771 evaluations) scores 18.58 and presses FINISH, and replays to exactly that score. It is not comparable with Table 5: its first generation was seeded with an earlier champion (`seed_from` in `results/climbers/best_climber.json`).

## 9. Correctness tests

58 unit tests run on every push in GitHub Actions (`.github/workflows/tests.yml`), in under a second.

| Test file | Tests | What they check |
|---|---|---|
| `tests/ga/test_evolution.py` | 18 | initialisation in [0, 1]; tournament returns the best contestant; blend children are convex combinations; mutation stays in [0, 1]; the budget is counted exactly; scored genomes are never re-evaluated; elites survive; max_generations_without_gain and stop requests end runs; the same seed gives the same run |
| `tests/ga/test_fitness.py` | 21 | checkpoints need a held, supported window and count in order; FINISH needs a sustained grip; each jump caught is worth 1 and FINISH 2 more; a near miss is worth less than a catch; speed credit stays under 0.5 |
| `tests/body/test_contacts.py` | 5 | a slow hand inside the hold patch grips, but not when too far, too fast, cooling down or on a foot chip; a fresh catch survives an overload that breaks an old grip; a hand pulled off its pin breaks; a ledge only supports a mostly upward push |
| `tests/controller/test_genome.py` | 5 | genes map linearly onto their ranges; move weights are normalised; a wrong genome length is rejected |
| `tests/benchmarks/test_random_search.py` | 4 | exact budget; best-so-far never drops; determinism; pool and single process give the same result |
| `tests/benchmarks/test_hill_climber.py` | 4 | exact budget; never evaluates a copy of its parent; never gets worse; determinism |
| `tests/test_import_boundary.py` | 1 | the GA core never imports physics, rendering or I/O libraries |

Two more checks: splitting the GA into one file per operator gave identical results on 5 seeds, and every stored champion replays to its stored score.

## 10. Reproducing these results

From `rock_climber/`, with Python 3.14.7 and `uv sync` (numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pymunk 7.3.1, pygame-ce 2.5.8, coco-experiment 2.8.4, cocopp 2.9.4):

```sh
uv run python -m benchmarks.run_bbob --sweep                                       # every BBOB configuration in §3-5 (30-60 min)
uv run python -m benchmarks.run_bbob --summary ga hill random   # Table 2 and Fig. 1
uv run python -m benchmarks.run_bbob --summary                  # Table 3
uv run python -m benchmarks.compare_published                          # Table 4 (downloads archive data on first use)
uv run python -m cocopp -o benchmarks/saved_runs/bbob/ppdata benchmarks/saved_runs/bbob/exdata/ga benchmarks/saved_runs/bbob/exdata/random \
    benchmarks/saved_runs/bbob/exdata/hill bbob/2009/GA_nicolau bbob/2009/RANDOMSEARCH_auger bbob/2009/BIPOP-CMA-ES_hansen
uv run python -m benchmarks.run_climber --algo ga --seeds 0-29  # §8 (likewise --algo random)
uv run python -m benchmarks.run_climber --summary
```

## References

[1] N. Hansen, S. Finck, R. Ros, and A. Auger, "Real-parameter black-box optimization benchmarking 2009: Noiseless functions definitions," INRIA, Res. Rep. RR-6829, 2009.  
[2] N. Hansen, A. Auger, R. Ros, O. Mersmann, T. Tušar, and D. Brockhoff, "COCO: A platform for comparing continuous optimizers in a black-box setting," *Optimization Methods and Software*, vol. 36, no. 1, pp. 114–144, 2021.  
[3] J. Derrac, S. García, D. Molina, and F. Herrera, "A practical tutorial on the use of nonparametric statistical tests as a methodology for comparing evolutionary and swarm intelligence algorithms," *Swarm and Evolutionary Computation*, vol. 1, no. 1, pp. 3–18, 2011.  
[4] SciPy developers, "scipy.stats.ranksums," SciPy v1.18.0 Manual. [Online]. Available: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ranksums.html  
[5] A. Auger and R. Ros, "Benchmarking the pure random search on the BBOB-2009 testbed," in *Proc. GECCO '09 Companion*, Montréal, QC, Canada, 2009.  
[6] J.-B. Mouret and J. Clune, "Illuminating search spaces by mapping elites," arXiv:1504.04909, 2015.  
[7] M. Nicolau, "Application of a simple binary genetic algorithm to a noiseless testbed benchmark," in *Proc. GECCO '09 Companion*, Montréal, QC, Canada, 2009.  
[8] N. Hansen, "Benchmarking a BI-population CMA-ES on the BBOB-2009 function testbed," in *Proc. GECCO '09 Companion*, Montréal, QC, Canada, 2009.  
[9] F. Herrera and M. Lozano, "Two-loop real-coded genetic algorithms with adaptive control of mutation step sizes," *Applied Intelligence*, vol. 13, pp. 187–204, 2000.  
[10] K. Deb and R. B. Agrawal, "Simulated binary crossover for continuous search space," *Complex Systems*, vol. 9, pp. 115–148, 1995.  
[11] D. H. Wolpert and W. G. Macready, "No free lunch theorems for optimization," *IEEE Transactions on Evolutionary Computation*, vol. 1, no. 1, pp. 67–82, Apr. 1997.  
[12] A. Vargha and H. D. Delaney, "A critique and improvement of the CL common language effect size statistics of McGraw and Wong," *Journal of Educational and Behavioral Statistics*, vol. 25, no. 2, pp. 101–132, 2000, doi: 10.3102/10769986025002101.
