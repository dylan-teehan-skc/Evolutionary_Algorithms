# What does our basic GA algorithm have and how do we refactor it to be suitable for GP:

Initially I created GA.py which does everything, when expanding this code so it's suitable for extension we have to think about how we actually structure this code so we can reuse necessary parts and that we can maintain this codebase for both our GA and GP code. 

Following SOLID principles we split each stage up into its own associated file, creating main.py that serves only as the entry. 

The main generic parts of any evolutionary algorithm are:

- Initialisation
- Selection
- Eliteism
- Crossover
- Mutation
- Calculating fitness
- The evolution loop

Breaking it down into these digestible parts, we then planned our codebase structure to align with this abstraction

I then looked at what the differences between GA and GP are:

| Stage | GA | GP |
|---|---|---|
| Initialisation | A population of random fixed-length arrays of bits. | Ramped half-and-half. Half full (every branch reaches max depth), half grow (branches can stop early). |
| Selection | Tournament. Pick k at random and the fittest becomes a parent. | Tournament, same as GA. |
| Elitism | Copy the best few unchanged into the next generation. | Same as GA. |
| Crossover | Pick a cut point and swap the segments between the two parents. | Pick a random node in each parent and swap the subtrees below them. |
| Mutation | Flip a bit or nudge a value at a random position. | Pick a node and replace its subtree with a newly grown random subtree. |
| Calculating fitness | Decode the array and score it with the objective function. | Run the tree on the data and measure the error against the targets. |
| The evolution loop | Evaluate → select → crossover → mutate → repeat. Evolves the best set of parameters for a problem whose structure is already fixed. | Same loop as GA. Evolves programs or expressions and finds the structure itself. Representation is a tree: function set (+, −…) for internal nodes, terminal set (x, constants) for leaves. |
| Constraints | Fixed length. | Leaves must be terminals, and there’s a max tree depth. |
| Output | A solution vector. | An executable program or expression. |

Updates required to go from GA to GP:

loads config.yaml crossover rate, mutation rate, max_tree_depth - using python dependancy manager uv - representation of population - initialize - half and half (grow and full) - ensure leaf nodes are not function nodes and are (function set and terminal set) - crossover you need to pick a node - mutation should be able to grow a tree to a single depth - ensure leaf nodes aren't function sets - fitness evaluation 

Pick a particular data structure you want to use (tree based)

https://gatree.readthedocs.io/en/latest/
Selection: Use tournament by default

For now we want to use a simpler library for as librarys like gatree will do most of the work for us and abstract a lot of the complexity from us. So the library we will be using is treelib. Its a simple tree library that we can use for our genomes.

https://treelib.readthedocs.io/en/latest/

## Architecture diagrams

We split the code into three layers. main.py picks the operators and hands them to the evolution loop, so we don't have to change the loop when we move from bit lists to trees.

![Architecture layers](../earlier_work/ladder_climber/figures/architecture_layers.png)

This is what happens in one run. We score everyone and check if we should stop. If not, we keep the elites and breed children until the population is full, then go again.

![One run of evolve](../earlier_work/ladder_climber/figures/evolve_loop.png)

This is our GA as it is now. Each stage has its own file, and main.py passes each function into evolve.

![Current GA modules](../earlier_work/ladder_climber/figures/ga_module_uml.png)

This is our plan for the GP. evolve and tournament selection stay the same, but we need new versions of the other operators. tree.py and treelib will handle the trees.

![Planned GP modules](../earlier_work/ladder_climber/figures/gp_target_uml.png)

## Making selection extensible

At first selection was hardcoded. runner.py always used tournament selection and passed the whole `selection` block of config.yaml straight into it. That was fine with one method, but we want to try others, like roulette, without touching the evolution loop or rewriting the runner every time.

So we changed config.yaml to name the method and give each method its own block of settings:

```yaml
selection:
  method: tournament # tournament or roulette
  tournament:
    tournament_size: 3
```

In runner.py, a `SELECTIONS` dictionary maps each name to its function, the same pattern we already use for `ALGORITHMS` (ga or gp). The `selection(config)` function looks up the method and passes it only that method's settings. A method with no settings, like roulette, doesn't need a block at all. Every selection function has the same signature, `(population, fitness_scores)` plus its own settings, so evolve.py doesn't care which one it gets.

Adding a new method now takes three steps:

1. Write the function in selection.py.
2. Add it to `SELECTIONS` in runner.py.
3. Set `method:` in config.yaml.

### Roulette selection

Roulette (fitness proportionate) selection picks each individual with probability proportional to its fitness. The textbook version assumes all fitness is positive, but our GP fitness is negative error, where 0 is perfect and everything else is below zero. To make one function work for both GA and GP, we shift the scores so the worst individual scores 0 and use those as the weights. If everyone has the same fitness, all the weights are 0, so we pick uniformly instead.

We checked that it picks with the right probabilities. With scores of [-10, -5, 0] the weights are 0, 5 and 10, and over 30,000 picks we got roughly 0%, 33% and 67%, as expected.

What we noticed when comparing it to tournament:

- **GP:** roulette still found an exact fit to our points, `(x + 1)(x³ + x)`, with fitness 0.
- **GA (OneMax):** roulette got to 99 out of 100 in 50 generations, while tournament got to 100. This is a known weakness of roulette. Near the end, when everyone's fitness is close (98, 99, 100), the best individual is barely more likely to be picked than the rest, so selection pressure fades. Tournament only cares about who is better, not by how much, so it doesn't have this problem.
- Because of the shift, the worst individual in each generation can never be picked.

We're keeping tournament as the default for both GA and GP.

# Moving from GP to a real-world example

## Possible direction: evolving virtual creatures

We're considering simulating creatures and evolving them, based on Karl Sims' *Evolving Virtual Creatures* (SIGGRAPH '94).

https://www.karlsims.com/papers/siggraph94.pdf

In the paper, each creature's genotype is a directed graph. The graph describes both its body (3D blocks connected by joints) and the neural network that controls it, so the body and the brain evolve together. The creatures are run in a physics simulation and scored on tasks like swimming, walking, jumping and following a target.

This ties in with what we already have. Like our GP trees, the genotype is a structure, not a fixed-length array, so evolution finds the shape itself rather than just tuning parameters. Our evolution loop and selection would stay the same. We'd need new representation, crossover, mutation and fitness code, and a physics simulation to measure fitness.

We haven't decided yet, but it's an interesting avenue for us to go down.

## Our idea: a stick figure climbing a ladder

Instead of evolving a whole creature like Sims, we're starting with something smaller: a 2D stick figure that learns to climb a ladder.

- **The body is fixed.** We design it by hand: a torso and two arms, each with an upper and lower segment, connected by joint motors. The legs are only for looks in the first version.
- **The ladder** is a set of rungs that the hands can grip.
- **Climbing** means alternating hands: one hand holds a rung while the other reaches for the next rung up, then the body pulls itself up.
- **The GA evolves only the controller**, not the body. The controller is a hand-designed four-phase state machine, and the GA tunes its numbers (joint targets, phase durations and motor gains).
- **Fitness is how high the torso gets**, but only through real physical motion and valid grips. The body can't be teleported upwards.

The physics runs in Pymunk. A Pygame window is only for watching a run, not for scoring it.

![Robot and ladder model](../earlier_work/ladder_climber/figures/robot_ladder_model.png)

The two papers below back up the two main choices in this design: fixing the body and evolving only the controller, and making the fitness function hard to cheat.

## Supporting papers for our design

### Fixing the body and evolving the controller

Gallagher et al. (1996), *Application of evolved locomotion controllers to a hexapod robot*.

https://www.sciencedirect.com/science/article/pii/S092188909600036X

Gallagher et al. (1996) showed that a GA evolving only the controller of a fixed, hand-designed body can produce effective locomotion. Their hexapod's body was designed by hand and never changed, and the GA evolved only the weights of its neural network controller. That was enough to produce working walking gaits.

We adopt the same split, fixing the body and evolving the controller, but apply it to a harder task (climbing, which needs grip and weight transfer) with a more constrained controller (a four-phase state machine rather than a neural network). This means we don't need Sims-style co-evolution of body and brain, which gives us a smaller search space and a cleaner experiment.

We treat this as a precedent, not proof:

- **Walking isn't climbing.** Their robot always had legs on the ground. It never had to grip, carry its weight on one hand or pull itself up against gravity, so whether our robot can climb is still our own research question.
- **The controller is different.** They evolved neural network weights. We evolve the settings of a hand-designed four-phase controller (joint targets, phase durations and servo gains). Both are a GA tuning numbers on a fixed controller structure, but ours is more constrained, which makes it easier to explain and fits our scope.
- **Sim-to-real doesn't apply to us.** Their gaits also worked on a real robot, but we stay in simulation, so we don't rely on that part of the paper.

What's new in our project is the task and the controller design, not the method.

### Guarding against evolution "cheating"

Lehman et al. (2020), *The Surprising Creativity of Digital Evolution*.

Lehman et al. (2020) document many cases where evolved agents met the letter of their fitness function while defeating its intent, often by exploiting physics-simulator bugs. More than 50 researchers contributed first-hand accounts, many of them about physics-simulated creatures like the ones we're building. Two of its categories matter most to us:

- **Misspecified fitness:** evolution optimises exactly what you measured, not what you meant.
- **Exploiting simulator bugs:** creatures use numerical glitches, such as faulty collisions or energy appearing from nowhere, to score.

We therefore defined fitness only on verified, sustained torso ascent while gripping, capped all actuator authority, and validated champions by replay. Each rule blocks a type of exploit the paper documents:

| Our rule | What it prevents |
|---|---|
| Fitness uses torso height, not hand or head | Scoring by stretching an arm up without climbing |
| Height must be held for at least 0.25 s with a grip | Jumping or flinging upward, then falling |
| No teleporting, and grips only within 0.05 | Exploiting how grips are created |
| Capped motor force and speed, and non-finite positions are rejected | Exploiting solver instability for "free" energy |
| Inspect replays, not just scores | Catching exploits that the metrics don't |

This is why our fitness function is more complicated than just measuring height. The paper suggests a simple height-based score would almost certainly be exploited.

# Progression V1: the first ladder climb (commit c4ec512)

This commit is the first working version of the ladder climber in `real_ga/`. The body and the controller structure are designed by hand. The GA only ever sees a list of numbers, and those numbers tune the controller.

## What the genome looks like

The genome is **23 genes, and each gene is a float in [0, 1]**. `decode()` in `src/climb/controller.py` turns each gene into a real value in its own range with `value = lo + g × (hi − lo)`.

![V1 genome](../earlier_work/ladder_climber/figures/ladder_genome_v1.svg)

| Genes | What they are | Range after decode |
|---|---|---|
| 0–15 | 4 poses × 4 arm joint targets (right shoulder, right elbow, left shoulder, left elbow), one pose per phase | shoulders −2.9 … 0.4 / −0.4 … 2.9 rad, elbows 0 … ±2.4 rad |
| 16–19 | How long each phase can last before it gives up | 0.2 … 2.0 s |
| 20–22 | Servo gains: `kp`, `kd`, and `rate_scale`, which caps motor speed | 1 … 20, 0 … 2, 0.2 … 1.0 (× 6 rad/s) |

Why normalise to [0, 1] instead of storing radians and seconds directly? The genes have very different units, so one mutation size (σ = 0.1) would otherwise mean very different things for each of them. In [0, 1] it means "10% of the gene's range" for every gene.

### What each gene does

The controller is a four-phase state machine: **reach right → pull → reach left → pull → …**

- **Pose genes:** on every tick (60 Hz), each joint motor drives toward `pose[phase]`, using `rate = kp·(target − angle) − kd·speed`, clamped to ±6·`rate_scale` rad/s.
- **Timeout genes:** a phase ends when its timeout runs out, or early once the reaching hand grips a rung higher than the one it started on.
- **Reach phases:** the reaching hand lets go, but only if the other hand is holding, and grabs the nearest rung above it within 4 cm.
- **Pull phases:** both hands hold while the joints move to the pull pose, which lifts the torso.

The legs are passive springs in V1 and are only there for looks.

## How we evolve it

The GA is in `src/realga.py`. It's a real-coded GA, so the genes are floats instead of the bits our first GA used.

![Evolution loop](../earlier_work/ladder_climber/figures/ladder_evolve.svg)

1. **Initialise:** 30 genomes, with every gene drawn uniformly at random from [0, 1].
2. **Evaluate:** decode the genome, run a 10 s Pymunk episode (600 control ticks), record the trace, and score it.
3. **Elitism:** the best 2 go into the next generation unchanged. They keep their scores and aren't simulated again.
4. **Tournament selection:** pick 3 genomes at random, and the fittest becomes a parent. We do this twice to get two parents.
5. **Blend (arithmetic) crossover:** for each gene, draw `w ~ U(0,1)`. One child gets `w·a + (1−w)·b` and the other gets the mirror. This can't happen with bits: a child can land anywhere between its parents.
6. **Gaussian mutation:** each gene, with probability 0.15, gets `+ N(0, 0.1)` added and is clamped back into [0, 1].

The budget is **1500 unique evaluations**. A cache means a genome we've already seen is never simulated again. One seeded RNG (seed 42) makes the whole run reproducible.

After evolution, `main.py` takes every generation whose best score beat all the earlier ones and replays it. It checks that the stored genome gives exactly its stored score before stitching the clips into `progression.mp4`, so the video really shows the champion.

## How we decide fitness

![Fitness](../earlier_work/ladder_climber/figures/ladder_fitness.svg)

Fitness is calculated after the episode, from the recorded trace. It follows the anti-cheating rules from the Lehman et al. section above.

- **Verified rungs (the integer part).** We slide a window over the trace. A window only counts if at least one hand grips for 0.25 s straight. In each window we take the worst frame: the lowest rung held and the lowest torso height. Rung `k` counts only if a hand is on rung ≥ k **and** the torso is held at least (k − ½) rungs above where it started. Flinging upward and falling doesn't count, because the worst frame is low.
- **Partial credit:** `+ 0.5 ×` the best held torso rise beyond the last verified rung, capped at one rung. This gives evolution a gradient before it has climbed anything, but it's always worth less than a real rung.

`score = verified_rungs + 0.5 × partial_rise`

## Results

![Results](../earlier_work/ladder_climber/figures/ladder_results.svg)

With seed 42, the best random genome in generation 0 already scores 1.5. Over 54 generations (1500 evaluations), V1 climbed to **13.10: 13 verified rungs in 10 seconds**. It improved in steps of about one rung, which fits the scoring.

Video: [ladder_progression_v1.mp4](../earlier_work/ladder_climber/results/progression.mp4)

# Progression V2 and V3: legs, swing and a harder ladder (commit 37c2849)

`main.py` now saves each new video as `progression_vN.mp4` and never overwrites the old ones. `progression_v2` and `progression_v3` are two runs of this same code, so there is no separate V2 version of the genome. Everything below applies to both.

The aim of this commit is to make the climber handle **gaps wider than it can reach from a still hang**. That needs a swing, so the genome grows from 23 to 50 genes.

## What the genome looks like now

![V3 genome](../earlier_work/ladder_climber/figures/ladder_genome_v3.svg)

| Genes | What they are | New? | Range after decode |
|---|---|---|---|
| 0–15 | 4 arm poses × 4 arm joints | no | same as V1 |
| 16–31 | 4 leg poses × 4 leg joints (right hip, right knee, left hip, left knee) | **yes** | hips ±1.2 rad, knees 0 … ±1.2 rad |
| 32 | Shoulder swing amplitude (both shoulders together) | **yes** | 0 … 1 rad |
| 33 | Swing frequency, one clock for the whole body | **yes** | 0.3 … 2 Hz |
| 34–37 | Swing amplitude of each leg joint | **yes** | 0 … 1 rad |
| 38–39 | Phase lag of each leg | **yes** | 0 … 2π rad |
| 40–43 | Phase timeouts | no | 0.2 … 2.0 s |
| 44–46 | Servo gains `kp`, `kd`, `rate_scale` | no | same as V1 |
| 47 | Release: how long into a reach before the hand lets go | **yes** | 0 … 1.5 s |
| 48 | Catch: how long the hand stays open before it tries to grip | **yes** | 0 … 0.6 s |
| 49 | Dyno flag: let go with both hands (a jump) | **yes** | gene ≥ 0.5 → on |

### What the new genes do

- **Legs are now motor-driven** (capped at 20 N·m). There's no foot contact, so the legs can only swing in the air and shift momentum, like pumping on a playground swing. `decode()` joins each phase's 4 arm targets and 4 leg targets into one 8-joint pose.
- **Swing oscillator:** each joint's target is now `pose[phase] + swing(t)`. The shoulders add `aA·sin(2πft)` and each leg joint adds `a_j·sin(2πft − φ_leg)`. A pose is static, so this lets evolution find a rhythm, not just positions.
- **Grip timing:** in V1 the reaching hand let go and re-grabbed straight away. Now it lets go after `release` seconds, stays open for `catch` seconds while the body swings, and only then tries to grip the rung above. Grip timing is what makes a swing useful.
- **Dyno:** if the flag is on, the holding hand lets go too. Both hands can be off for up to 0.6 s. Any longer, or if the torso drops 1 m below where it started, counts as a fall and the episode ends.

The four-phase structure and the servo law are unchanged.

## How we evolve it

`realga.py` didn't change, so the operators, population size, elitism and tournament size are all the same as in V1. What changed is how `main.py` uses them:

- The GA now runs **twice, once on each ladder**, with 5000 evaluations each (up from 1500, because the search space has more than doubled).
- Each ladder gets its own run file (`L1_run.json`, `L2_run.json`), and both are stitched into one video.

![The two ladders](../earlier_work/ladder_climber/figures/ladder_l1_l2.svg)

- **L1:** even 0.25 m rungs, the same as V1.
- **L2:** each gap is 3 cm wider than the one below it (`pitch_growth: 0.03`). From a still one-hand hang, the free hand can reach 0.333 m. Gap 3 (0.34 m) is the first one wider than that, so from there on the climber has to swing.

## How we decide fitness now

The structure is the same as in V1, verified rungs plus partial credit, with four changes:

1. **Uneven rungs:** torso rise is converted into a fractional rung index using the real rung heights, instead of dividing by a fixed pitch.
2. **Reach bonus:** `+ 0.25 ×` the furthest the free hand's tip gets toward the next rung while the other hand holds. On wide gaps the torso might not rise for a while, but getting the hand closer is still progress, so this gives evolution something to follow.
3. **Partial credit stays below one rung:** the maximum is 0.5 + 0.25 = 0.75, so a verified rung always beats any amount of near-misses.
4. **Blow-ups score 0:** any non-finite position (NaN or inf from the physics solver) gives a score of 0 and stops the episode. This closes the "free energy from a solver glitch" exploit from Lehman et al.

`score = verified_rungs + 0.5 × partial_rise + 0.25 × reach`

## Results

With seed 42 and 5000 evaluations per ladder (179 generations):

| Run | Genes | Best score | Breakdown | Notes |
|---|---|---|---|---|
| V1 | 23 | 13.10 | 13 rungs + partial | 1500 evaluations |
| V3 on L1 (even) | 50 | 10.49 | 10 rungs + 0.49 rise | best found in generation 115 |
| V3 on L2 (widening) | 50 | 6.65 | 6 rungs + 0.50 rise + 0.15 reach | falls at about 8.9 s |

What we noticed:

- **On L2 the climber got past the static reach limit.** Rung 6 sits above gaps of 0.34, 0.37 and 0.40 m, all wider than the 0.333 m it can reach from a still hang, so the swing and grip-timing genes are doing real work.
- **On the even ladder, V3 does worse than V1** (10.49 vs 13.10), even with more than three times the budget. Our best explanation is the bigger search space. L1 doesn't need legs or swing, but V3 still has to search 27 extra genes. It also plateaued for long stretches (no improvement from about 1750 to 3250 evaluations). This is a single seed, so we treat it as an observation, not a result.
- **Neither champion uses the dyno** (gene 49 < 0.5 in both). Jumping hasn't been worth the risk yet.
- Both champions settled on almost the same swing frequency (about 1.0 Hz) and a high `kp` (about 17–18), which suggests these are good values for this body.

Video: [ladder_progression_v3.mp4](../earlier_work/ladder_climber/results/progression_v3.mp4)
