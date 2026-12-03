"""Random search baseline: score uniformly random genomes and keep the best.

Same interface and result shape as evolution.evolve, so a benchmark can swap one for the other with the same
evaluate, budget and seed. Genomes are drawn in batches of population_size, so its history has one entry per
batch, comparable to one GA generation.
"""
import math
import random

from src.ga.evolution import run_result
from src.ga.initialisation import initialise


def random_search(evaluate, gene_count, settings, seed, mapper=map):
    rng = random.Random(seed)
    best_score, best_genome, evaluations, history = -math.inf, None, 0, []
    while evaluations < settings["max_evaluations"]:
        batch = initialise(rng, min(settings["population_size"], settings["max_evaluations"] - evaluations), gene_count)
        for genome, score in zip(batch, mapper(evaluate, batch)):
            if score > best_score:
                best_score, best_genome = score, genome
        evaluations += len(batch)
        history.append({"gen": len(history), "best_score": best_score, "best_genome": list(best_genome),
                        "evaluations": evaluations})
    return run_result(history, evaluations)
