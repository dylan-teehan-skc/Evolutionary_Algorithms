"""Real-coded genetic algorithm on genomes in [0, 1]^n, plus the random-search and hill-climber baselines.

Every run uses one seeded random.Random, so the same seed and settings always give the same run.
`settings` holds population_size, elites, tournament_size, mutation_prob, mutation_sigma, max_evaluations
and optionally patience (stop after that many generations without a new best).
"""
import random


def initialise(rng, size, gene_count):
    return [[rng.random() for _ in range(gene_count)] for _ in range(size)]


def tournament(rng, population, scores, size, replace=True):
    contestants = rng.choices(range(len(population)), k=size) if replace else rng.sample(range(len(population)), size)
    return population[max(contestants, key=lambda i: scores[i])]


def blend(rng, parent_a, parent_b):
    """Arithmetic crossover: one random weight per gene; the two children mirror each other."""
    child_a, child_b = [], []
    for gene_a, gene_b in zip(parent_a, parent_b):
        weight = rng.random()
        child_a.append(weight * gene_a + (1 - weight) * gene_b)
        child_b.append((1 - weight) * gene_a + weight * gene_b)
    return child_a, child_b


def mutate(rng, genome, prob, sigma):
    return [min(1.0, max(0.0, gene + rng.gauss(0, sigma))) if rng.random() < prob else gene for gene in genome]


def diversity(population):
    """Mean Euclidean distance between every pair of genomes: how spread out the search still is."""
    pairs = [(a, b) for i, a in enumerate(population) for b in population[i + 1:]]
    return sum(sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 for a, b in pairs) / max(1, len(pairs))


def insert(archive, genome, score, cell):
    """MAP-Elites archive {cell: (score, genome)}: keep the genome if its cell is new or it beats the cell's best."""
    if cell in archive and archive[cell][0] >= score:
        return False
    archive[cell] = (score, list(genome))
    return True


class ScoreCache:
    """Scores genomes in batches; a genome scored before is not evaluated again and costs no budget.

    With an archive, `evaluate` returns (score, cell) and every scored genome is offered to the archive."""

    def __init__(self, evaluate, mapper, archive=None):
        self.evaluate, self.mapper, self.archive, self.scores = evaluate, mapper, archive, {}

    def __len__(self):
        return len(self.scores)

    def score(self, genomes):
        new = list(dict.fromkeys(tuple(genome) for genome in genomes if tuple(genome) not in self.scores))
        for key, result in zip(new, self.mapper(self.evaluate, [list(genome) for genome in new])):
            if self.archive is None:
                self.scores[key] = result
            else:
                self.scores[key] = result[0]
                insert(self.archive, key, result[0], result[1])
        return [self.scores[tuple(genome)] for genome in genomes]


def _first_generation(rng, settings, gene_count, seeds):
    population = initialise(rng, min(settings["population_size"], settings["max_evaluations"]), gene_count)
    for i, genome in enumerate(list(seeds)[:len(population)]):
        population[i] = list(genome)
    return population


def _next_generation(rng, population, scores, settings, room, pick_parent):
    """Elites carry over with their scores; the rest are tournament + blend + mutation children (at most `room`)."""
    ranked = sorted(range(len(population)), key=lambda i: scores[i], reverse=True)
    elites = [population[i] for i in ranked[:settings["elites"]]]
    wanted = min(settings["population_size"] - len(elites), room)
    children = []
    while len(children) < wanted:
        parent_a, parent_b = pick_parent(rng), pick_parent(rng)
        for child in blend(rng, parent_a, parent_b):
            children.append(mutate(rng, child, settings["mutation_prob"], settings["mutation_sigma"]))
    return elites, [scores[i] for i in ranked[:settings["elites"]]], children[:wanted]


def _record(history, population, scores, evaluations, **extra):
    best = max(range(len(population)), key=lambda i: scores[i])
    history.append({"gen": len(history), "best_score": scores[best], "best_genome": list(population[best]),
                    "evaluations": evaluations, "diversity": diversity(population), **extra})


def _result(history, evaluations):
    last = history[-1]
    return {"best_genome": last["best_genome"], "best_score": last["best_score"], "history": history,
            "evaluations": evaluations}


def evolve(evaluate, gene_count, settings, seed, mapper=map, seeds=(), on_generation=None, stop=None,
           archive_share=None):
    """Run the GA until the budget is spent, `patience` runs out, or stop() returns True.

    mapper(evaluate, genomes) scores one batch (a process pool's map runs it in parallel). Seed genomes replace the
    first random genomes of generation 0. With archive_share, evaluate returns (score, cell) and that share of
    parents comes from a MAP-Elites archive, so stepping-stone climbers keep breeding."""
    rng = random.Random(seed)
    archive = None if archive_share is None else {}
    cache = ScoreCache(evaluate, mapper, archive)
    population = _first_generation(rng, settings, gene_count, seeds)
    scores = cache.score(population)
    history = []

    def pick_parent(rng):
        if archive is not None and rng.random() < archive_share:
            return archive[rng.choice(sorted(archive))][1]
        return tournament(rng, population, scores, settings["tournament_size"])

    def record():
        if archive is None:
            _record(history, population, scores, len(cache))
        else:
            best_score, best_genome = max(archive.values(), key=lambda entry: entry[0])
            _record(history, population + [best_genome], scores + [best_score], len(cache), cells=len(archive))
        if on_generation:
            on_generation(history[-1])

    record()
    patience, generations_without_gain = settings.get("patience"), 0
    while (len(cache) < settings["max_evaluations"] and not (patience and generations_without_gain >= patience)
           and not (stop and stop())):
        elites, elite_scores, children = _next_generation(rng, population, scores, settings,
                                                          settings["max_evaluations"] - len(cache), pick_parent)
        population, scores = elites + children, elite_scores + cache.score(children)
        record()
        generations_without_gain = 0 if history[-1]["best_score"] > history[-2]["best_score"] else generations_without_gain + 1
    return _result(history, len(cache))


def evolve_qd(evaluate, gene_count, settings, seed, mapper=map, seeds=(), on_generation=None, stop=None, share=0.5):
    """evolve() with a MAP-Elites archive supplying `share` of the parents."""
    return evolve(evaluate, gene_count, settings, seed, mapper, seeds, on_generation, stop, archive_share=share)


def random_search(evaluate, gene_count, settings, seed):
    """Baseline: same budget and result shape; each "generation" is a batch of population_size samples."""
    rng = random.Random(seed)
    best_genome, best_score, evaluations, history = None, None, 0, []
    while evaluations < settings["max_evaluations"]:
        batch_size = min(settings["population_size"] - (settings["elites"] if history else 0),
                         settings["max_evaluations"] - evaluations)
        for genome in initialise(rng, batch_size, gene_count):
            score = evaluate(genome)
            if best_score is None or score > best_score:
                best_genome, best_score = genome, score
        evaluations += batch_size
        _record(history, [best_genome], [best_score], evaluations)
    return _result(history, evaluations)


def hill_climb(evaluate, gene_count, settings, seed):
    """(1+1) baseline: mutate every gene of the current best and keep the child if it is not worse."""
    rng = random.Random(seed)
    best_genome = initialise(rng, 1, gene_count)[0]
    best_score, evaluations, history = evaluate(best_genome), 1, []
    _record(history, [best_genome], [best_score], evaluations)
    while evaluations < settings["max_evaluations"]:
        child = mutate(rng, best_genome, 1.0, settings["mutation_sigma"])
        score = evaluate(child)
        evaluations += 1
        if score >= best_score:
            best_genome, best_score = child, score
        if evaluations % settings["population_size"] == 0 or evaluations == settings["max_evaluations"]:
            _record(history, [best_genome], [best_score], evaluations)
    return _result(history, evaluations)
