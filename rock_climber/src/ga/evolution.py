"""Generational genetic algorithm with elitism and optional MAP-Elites."""
import random
from itertools import combinations

from src.ga.crossover import blend
from src.ga.initialisation import initialise
from src.ga.mutation import mutate
from src.ga.selection import tournament


def insert(archive, genome, score, cell):
    if cell in archive and archive[cell][0] >= score:
        return False
    archive[cell] = (score, list(genome))
    return True


class ScoreCache:
    """Previously scored genomes cost no evaluation budget."""

    def __init__(self, evaluate, mapper, archive=None):
        self.evaluate = evaluate
        self.mapper = mapper
        self.archive = archive
        self.scores = {}

    def __len__(self):
        return len(self.scores)

    def score(self, genomes):
        keys = [tuple(genome) for genome in genomes]
        unseen = [key for key in dict.fromkeys(keys) if key not in self.scores]
        results = self.mapper(self.evaluate, [list(key) for key in unseen])
        for key, result in zip(unseen, results):
            if self.archive is None:
                self.scores[key] = result
            else:
                score, cell = result
                self.scores[key] = score
                insert(self.archive, key, score, cell)
        return [self.scores[key] for key in keys]


def diversity(population):
    """Mean distance between pairs of genomes."""
    distances = []
    for first, second in combinations(population, 2):
        squared_distance = sum((x - y) ** 2 for x, y in zip(first, second))
        distances.append(squared_distance ** 0.5)
    return sum(distances) / len(distances) if distances else 0.0


def _first_generation(rng, settings, gene_count, seeds):
    population = initialise(rng, min(settings["population_size"], settings["max_evaluations"]), gene_count)
    for i, genome in enumerate(list(seeds)[:len(population)]):
        population[i] = list(genome)
    return population


def _next_generation(rng, population, scores, settings, room, pick_parent):
    ranked = sorted(zip(scores, population), key=lambda entry: entry[0], reverse=True)
    elites = [genome for _, genome in ranked[:settings["elites"]]]
    child_count = min(settings["population_size"] - len(elites), room)
    children = []
    while len(children) < child_count:
        parents = pick_parent(), pick_parent()
        for child in blend(rng, *parents):
            child = mutate(rng, child, settings["mutation_prob"], settings["mutation_sigma"])
            children.append(child)
    return elites + children[:child_count]


def record_generation(history, population, scores, evaluations, archive=None, **extra):
    if archive:
        score, genome = max(archive.values(), key=lambda entry: entry[0])
        population = population + [genome]
        scores = scores + [score]
        extra["cells"] = len(archive)
    best = max(range(len(population)), key=lambda i: scores[i])
    history.append({"gen": len(history), "best_score": scores[best], "best_genome": list(population[best]),
                    "evaluations": evaluations, "diversity": diversity(population), **extra})


def run_result(history, evaluations):
    last = history[-1]
    return {"best_genome": last["best_genome"], "best_score": last["best_score"], "history": history,
            "evaluations": evaluations}


def evolve(evaluate, gene_count, settings, seed, mapper=map, seeds=(), on_generation=None, stop=None,
           archive_share=None):
    """With archive_share, evaluate returns (score, cell) and some parents come from the archive."""
    rng = random.Random(seed)
    archive = None if archive_share is None else {}
    cache = ScoreCache(evaluate, mapper, archive)
    population = _first_generation(rng, settings, gene_count, seeds)
    scores = cache.score(population)
    history = []

    def pick_parent():
        if archive is not None and rng.random() < archive_share:
            return archive[rng.choice(sorted(archive))][1]
        return tournament(rng, population, scores, settings["tournament_size"])

    stall_limit = settings.get("max_generations_without_gain")
    generations_without_gain = 0
    while True:
        record_generation(history, population, scores, len(cache), archive)
        if on_generation:
            on_generation(history[-1])

        if len(history) > 1:
            if history[-1]["best_score"] > history[-2]["best_score"]:
                generations_without_gain = 0
            else:
                generations_without_gain += 1

        remaining = settings["max_evaluations"] - len(cache)
        if remaining <= 0 or (stall_limit and generations_without_gain >= stall_limit):
            break
        if stop and stop():
            break

        population = _next_generation(rng, population, scores, settings, remaining, pick_parent)
        scores = cache.score(population)

    return run_result(history, len(cache))
