# AI Usage Declaration

CS6524 Evolutionary Algorithms, Group 8: Dylan Teehan and Edmund Phelan

This is the appendix to the [design document](design.md). We used generative AI tools in this project for **research** and **code generation**, as listed below. All design decisions, experiments and conclusions are our own, and we take full responsibility for the submitted work. Both of us can explain every part of the code, including the parts an AI tool generated.

## Tools used

| Tool | Model | Used by |
|---|---|---|
| Claude Code (VS Code extension and CLI) | Claude Opus 5.5 (`claude-opus-5-5`) | Edmund Phelan, Dylan Teehan |
| Claude (claude.ai chat) | Claude Opus 5.5 | literature search and explanations |

## Uses, outputs and validation

Prompts are quoted from our saved Claude Code sessions, and we have only fixed obvious typos. Long outputs are summarised.

| # | Date | Area | Prompt (extract) | Output | Kept / changed / rejected | How we validated it |
|---|---|---|---|---|---|---|
| 1 | 9 Nov | GA → GP refactor (`earlier_work/`) | "So we want to move from a GA to a GP … Can you confirm we have done these tasks? loads config.yaml crossover rate, mutation rate, max_tree_depth …" | A checklist comparing our code with our own requirements list (see `research_journal/provenance.md`) | **Kept** the gap list. The operator design (ramped half-and-half, subtree crossover) was ours, from the GA/GP table in the provenance notes | Ran GP on the symbolic regression benchmarks over 30 seeds (`experiment.py`) |
| 2 | 9 Nov | Reproducibility | "Now lets make the random seeds." | A seeded RNG passed through every operator, plus a 30-seed runner | **Kept**. The same pattern carries through to the final climber | Same seed gives the same run: unit test `test_evolution.py` (determinism) |
| 3 | 23 Nov | Literature | "add another section about this paper: Gallagher et al. (1996) showed that a GA evolving only the controller of a fixed, hand-designed body can produce effective locomotion …" | Prose for the provenance notes built around the papers we supplied | **Changed**: we picked the papers and wrote the argument. The AI tidied the wording. We read every cited paper ourselves | Checked each citation against the original paper |
| 4 | 3 Dec | Random search baseline | "yes commit and push, then build random search" | `benchmarks/random_search.py` with the same interface as the GA | **Changed**: we required it to start from the GA's first 30 genomes for each seed so neither gets a luckier start | `test_random_search.py`: exact budget, best-so-far never drops, determinism, pool and single-process runs identical |
| 5 | 3 Dec | Benchmark choice | "now what made you choose those bench marks?" and "Does a hill climber do that we're not already testing?" | It suggested BBOB f1, f3, f8, f15 (unimodal and multimodal, separable and non-separable) and a hill climber as a second baseline | **Kept** both after discussion. **Rejected** running all 24 BBOB functions, for time | The choice is justified against the literature in test report §1.3 |
| 6 | 3 Dec | BBOB harness and sweeps | "yes start on BBOB" and "yes shrink, commit and run the sweeps" | `run_bbob.py` (COCO via the `coco-experiment` package), `bbob_sweeps.sh`, smaller result files | **Changed**: fixed the instance mapping to the 2009 set (1–15) so 30 seeds cover each instance twice (commit `3e8f9a8`) | Our random-search medians are within about 10% of the archive's RANDOMSEARCH_auger on all 8 problems. Our GA results land between published algorithms (test report Table 4) |
| 7 | 3 Dec | Hill climber | "And so what other tasks after we add that do we need to do?" | `benchmarks/hill_climber.py`, the GA's mutation operator with no population | **Kept** | `test_hill_climber.py`: exact budget, never evaluates a copy of its parent, never gets worse, climbs a smooth hill, determinism |
| 8 | 3–4 Dec | Analysis, plots, test report | "yes start with cocopp and the test report" and "fill in table 5 in the test report" | `literature.py`, the convergence and ECDF figures, the summary tables, a draft of the test report | **Changed**: we rewrote the analysis and checked every number against the JSON results. Claims that one algorithm beats another are made only where the Wilcoxon test supports them | Tables are generated from the result files, not typed in. Statistics use `scipy.stats.ranksums` |
| 9 | 9 Nov–4 Dec | Unit tests | (asked for with each feature above) | Most of the 53 unit tests in `rock_climber/tests/` | **Kept** after review against the behaviour each test claims to check | All 53 pass locally and in GitHub Actions CI on every push (`.github/workflows/tests.yml`) |

## What we did not use AI for

- The project idea (an evolved climber), the Assignment 01 design and the research questions.
- The choice of operators and parameter values (§6 and §8 of the design document are unchanged from Assignment 01).
- Running the experiments. We ran all benchmark runs on our own machines: Dylan ran the GA and Edmund ran random search.
- The conclusions in the test report.

## General validation practice

AI-generated code was never committed without being run. In order of strength, the evidence is:

1. **Unit tests**: 53 tests covering every GA operator, the fitness function, the genome and both baselines, run in CI.
2. **Equivalence checks**: refactors were accepted only if they gave identical results on fixed seeds.
3. **External comparison**: BBOB results agree with the published COCO archive where they should (random search), and sit plausibly among published GAs (test report §6).
4. **Replay**: stored champion genomes reproduce their stored fitness exactly.
5. **Review**: both of us read the generated code. Commit messages describe each change.
