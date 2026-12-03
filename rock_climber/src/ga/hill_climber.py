"""Hill climber baseline: one genome, the GA's Gaussian mutation, keep the child unless it scores worse.

This is the GA with the population, selection and crossover taken away, so comparing the two measures what those
parts add. Same interface and result shape as evolution.evolve; the history has one entry per population_size
evaluations, comparable to one GA generation. A child equal to its parent is redrawn, so no evaluation is wasted.
Ties are accepted, which lets the climber drift across flat stretches of the fitness landscape.
"""
import random

from src.ga.evolution import run_result
from src.ga.initialisation import initialise
from src.ga.mutation import mutate


def hill_climber(evaluate, gene_count, settings, seed, mapper=map):
    """`mapper` is accepted for the common interface but unused: each step depends on the one before."""
    rng = random.Random(seed)
    current = initialise(rng, 1, gene_count)[0]
    current_score, evaluations, history = evaluate(current), 1, []
    while evaluations < settings["max_evaluations"]:
        child = current
        while child == current:
            child = mutate(rng, current, settings["mutation_prob"], settings["mutation_sigma"])
        child_score = evaluate(child)
        evaluations += 1
        if child_score >= current_score:
            current, current_score = child, child_score
        if evaluations % settings["population_size"] == 0 or evaluations == settings["max_evaluations"]:
            history.append({"gen": len(history), "best_score": current_score, "best_genome": list(current),
                            "evaluations": evaluations})
    return run_result(history, evaluations)
