# Quote map

Each quote we used and what we used it for.

## ARCHITECTURE.md

| Ref | Source | Quote | Used for |
|---|---|---|---|
| [1] | Pymunk docs | "It is built on top of Munk2D, a fork of the very capable 2D physics library Chipmunk2D." | the physics engine |
| [2] | C4 model | "A set of hierarchical diagrams - system context, containers, components, and code." | how we draw the diagrams |
| [3] | ISO/IEC/IEEE 42010 | not quoted | views answer concerns |
| [4] | Larsen & Moghaddam 2026 | "designed for deterministic software and cannot capture probabilistic behavior" | where randomness enters |

## design.md

| Ref | Source | Quote | Used for |
|---|---|---|---|
| [1] | Naderi et al. 2017 | "a graph-based highlevel path planner with low-level sampling-based optimization" | planner + low-level control split |
| [2] | Gallagher et al. 1996 | "that these controllers are amenable to hardware implementation" | evolve the controller, fix the body |
| [3] | Ryan et al. 1998 | "Using a variable length linear genome to govern how a Backus" (paraphrased) | why not grammatical evolution |
| [4] | Herrera & Lozano 2000 | "the real-coding approach seems particularly natural when tackling optimization problems of parameters with variables in continuous domains" | why real-coded |
| [4] | Herrera & Lozano 2000 | "making sure that the best performing chromosome always survives intact from one generation" | elitism |
| [5] | Ng et al. 1999 | "some well-known bugs in reward shaping procedures are shown to arise from non-potential-based rewards" | risk in the fitness extras |
| [6] | Lehman et al. 2020 | "digital evolution often acts to fulfill the letter of the law (i.e. the fitness function)" | fitness exploits |
| [7] | Miller & Goldberg 1995 | "the more competitors, the higher the resulting selection pressure" | tournament size |
| [8] | Mouret & Clune 2015 | "to find the highest-performing solution at each point in a low-dimensional" | MAP-Elites archive |
| [9] | Hansen et al. 2021 (COCO) | "Runtime is our central performance measure" | BBOB target and tools |
| [10] | Pymunk docs | see ARCHITECTURE [1] | physics engine |
| [11] | pygame-ce | "pygame - Community Edition is a free open-source Python library for multimedia applications (like games)" | replay videos |
| [12] | Harris et al. 2020 | "NumPy is the primary array" programming library | arrays |
| [13] | SciPy docs | "Compute the Wilcoxon rank-sum statistic for two samples." | rank-sum test |
| [14] | Hunter 2007 | "Matplotlib is a 2D graphics package used for Python" | plots |
| [15] | uv docs | "An extremely fast Python package and project manager, written in Rust." | locked installs |

## test_report.md

| Ref | Source | Quote | Used for |
|---|---|---|---|
| [1] | Hansen et al. 2009 (RR-6829) | "Linear transformations of the search space are applied to derive non-separable functions from separable ones" | the BBOB functions |
| [2] | Hansen et al. 2021 (COCO) | "runtime is our central performance measure" | fixed-target measure |
| [2] | Hansen et al. 2021 (COCO) | "empirical cumulative distribution functions of runtimes (runtime ECDFs)" | ECDF plots |
| [3] | Derrac et al. 2011 | "the test problems of the CEC'2005 special session on real parameter optimization" | CEC suites |
| [3] | Derrac et al. 2011 | "the lack of the required properties for a proper application of parametric procedures" | nonparametric tests |
| [4] | SciPy docs | "Compute the Wilcoxon rank-sum statistic for two samples." | rank-sum test |
| [5] | Auger & Ros 2009 | "sampled uniformly in [−5, 5]D" | random search baseline |
| [6] | Mouret & Clune 2015 | see design [8] | MAP-Elites |
| [7] | Nicolau 2009 | "The current paper therefore adapts the original, simple binary GA to a continuous domain problem" | GA_nicolau |
| [8] | Hansen 2009 | "two interlaced restart strategies" | BIPOP-CMA-ES |
| [9] | Herrera & Lozano 2000 | "from the interval [Min − I·α, Max + I·α]" | BLX-α |
| [10] | Deb & Agrawal 1995 | "search power is similar to that of the single-point crossover" | SBX |
| [11] | Wolpert & Macready 1997 | "for any algorithm, any elevated performance over one class of problems is offset by performance over another class" | no free lunch |
| [12] | Vargha & Delaney 2000 | not quoted | Â₁₂ effect size |
