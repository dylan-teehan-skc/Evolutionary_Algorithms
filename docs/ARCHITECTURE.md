# Rock Climber: Architecture

The rock climber evolves a controller for a two-dimensional (2D) stickman that climbs a simulated rock wall. A real-coded genetic algorithm (GA) breeds genomes of 36 numbers, each genome is scored by one climb in the Pymunk physics engine [1], and the best climbers are saved and rendered as a video.

Everything after a genome is chosen (decoding it, simulating the climb and scoring it) is deterministic, so **a genome always gets the same score**. Most of the decisions below exist to protect that one property, because it is what lets us cache scores, keep elites without simulating them again, and check every saved champion by replaying it.


## How we describe the architecture

Planning the architecture, we looked at how others describe a system, so the diagrams would show problems before we ran into them:

- **The C4 model** [2]: "a set of hierarchical diagrams - system context, containers, components, and code", each zooming in on the last.
- **ISO/IEC/IEEE 42010** [3]: the standard for architecture descriptions. It describes a system through *views*, where each view answers the *concerns* of particular stakeholders.
- **RAD-AI** [4]: an extension to C4 and arc42 for AI systems, which argues that both were "designed for deterministic software and cannot capture probabilistic behavior".

We use C4 for the diagrams and borrow ISO 42010's idea that every view answers one concern. The system is one Python process with a pool of worker processes, so the context and container levels add nothing; we draw the components (Fig. 2) and one run end to end (Fig. 3). Instead of a separate RAD-AI diagram, both figures mark in red the one place randomness enters (§4).


## 1. Diagram legend

![Legend](diagrams/legend.png)


## 2. Components

![Modules](diagrams/arch-2-modules.png)

Each box is a file or package in `rock_climber/src`, and an arrow means one uses the other. If there's no arrow, it can't.

| Module | Job |
|---|---|
| `train.py` | Entry point: reads `config.yaml`, runs the search, saves the best climbers, renders the video |
| `ga/` | The GA: initialisation, selection, crossover, mutation, the generation loop and the score cache |
| `sim/episode.py` | Runs one climb and records a compact trace |
| `sim/climber.py` | The Pymunk body: builds the stickman, applies commands, steps the physics |
| `controller/` | Decodes the genome and decides every move: planner, jump, motor commands |
| `body/` | Limb geometry, grip rules and torso pose search |
| `walls/` | The wall: holds, start holds, checkpoints and jumps |
| `video/` | Picks which generations get a clip and draws them with pygame |

The two coloured boxes are the two most important rules:

- **`sim/climber.py` (amber) is the only file that calls Pymunk.** The controller returns a command and never drives a motor itself, so `controller/` and `body/` can be unit tested without running the physics.
- **`ga/evolution.py` (red) is the only code that draws random numbers.** Everything else is a function of the genome.

This diagram also showed a gap. The GA needs to score climbers, but if `ga/` imported climbing code it could no longer run on the BBOB benchmarks. Instead, `train.py` hands the GA an `evaluate(genome)` function, so the GA only asks "what is this genome's score?", not how it is worked out. This is why the same, unchanged GA runs both the climber and the benchmarks in the test report. The score cache lives in `ga/evolution.py` next to the loop that uses it, and `ga/fitness.py` holds only the climbing fitness function, so the GA loop never imports `fitness.py`.


## 3. One training run, end to end

![Runtime](diagrams/arch-3-runtime.png)

This is a sequence diagram: each column is a file or library, and time goes from top to bottom. Solid arrows are calls, dashed arrows are replies.

1. `train.py` calls `runner.py`, which starts a pool of 8 workers and calls `evolution.py`.
2. Each generation, `evolution.py` scores every genome through its score cache, which answers repeats and elites without simulating them.
3. Every new genome goes to `episode.py`, which runs the climb. Every 1/60 s it asks `control.py` what to do and passes the command to `climber.py`, which runs 8 Pymunk substeps.
4. The climb ends at the top, on a fall or stall, or after 420 s, and `fitness.py` turns the trace into one score.
5. Before rendering the video, `train.py` replays each saved genome and stops with an error if its score differs.

Almost all the run time is in step 3, inside the physics. That is why climbs are spread over 8 workers, why the cache exists, and why the population is only 30. Step 5 is what enforces the protected property.


## 4. Where randomness enters

RAD-AI's concern is where a system stops being repeatable [4]. The climber has one such place: the seeded `random.Random` that `evolve()` creates and passes to initialisation, selection, crossover and mutation (red in Figs. 2 and 3). The physics, the controller and the fitness function use no randomness, so the same seed gives the same run and the same genome gives the same score. The only other generator is a fixed-seed one in `video/render.py`, which picks how holds look and never touches scoring.


## Decisions

| # | Decision | Rejected | Why |
|---|---|---|---|
| 1 | The GA is given an `evaluate(genome)` function | The GA imports the simulation | The same GA runs on BBOB, so it can be compared with published results |
| 2 | One seeded `random.Random` passed to every operator | The global `random` module | Same seed, same run; a test checks this |
| 3 | The controller returns a command; only `climber.py` calls Pymunk | Controller code that drives motors | The controller can be tested without physics |
| 4 | Scores are cached by genome | Simulating elites and duplicates again | A repeat would cost 1 to 5 s and return the same number |
| 5 | A worker pool only when `workers > 1` | Always using a pool | One process is easier to debug |


## What drawing the diagrams changed

| Diagram | Problem it showed | Fix |
|---|---|---|
| Components | The old module diagram named `main.py` and `scoring/fitness.py`, which no longer exist | Redrawn from the current imports |
| Components | The GA would need to import climbing code to score climbers | `evaluate` passed in by `train.py` |
| Runtime | The `fitness.py` docstring says the fractional terms stay under 1, but their maxima add up to 1.79 | The design document states the real bound |


## Rules a newcomer must know

1. **Only `sim/climber.py` talks to Pymunk.** `ga/`, `controller/`, `body/` and `walls/` never import Pymunk, pygame or file I/O; `tests/test_import_boundary.py` fails the build if they do.
2. **Only the `rng` from `evolve()` draws random numbers.** Anything else breaks replay.
3. **A genome always gets the same score.** Scoring never depends on time, threads or rendering.
4. **Settings live in `config.yaml`**, not as constants in code.
5. **Run `uv run python -m unittest` before every commit.** All 58 tests run in under a second.


## References

[1] V. Blomqvist, "Pymunk." [Online]. Available: https://www.pymunk.org/en/latest/

[2] S. Brown, "The C4 model for visualising software architecture." Accessed: Dec. 10, 2026. [Online]. Available: https://c4model.com/

[3] *Software, Systems and Enterprise — Architecture Description*, ISO/IEC/IEEE 42010:2022, 2nd ed., Nov. 2022.

[4] O. A. Larsen and M. T. Moghaddam, "RAD-AI: Rethinking architecture documentation for AI-augmented ecosystems," in *Proc. IEEE 23rd Int. Conf. Software Architecture Companion (ICSA-C)*, 2026, pp. 229–236, doi: 10.1109/ICSA-C68850.2026.00054.
