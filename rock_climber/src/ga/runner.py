"""Runs one search (the GA by default, or random search), on one process or a pool of worker processes."""
from multiprocessing import Pool

from src.ga.evolution import evolve


def run(evaluate, gene_count, settings, seed, workers=1, search=evolve, **options):
    """One seeded run. `evaluate` must be picklable (a module-level function or partial) when workers > 1."""
    if workers == 1:
        return search(evaluate, gene_count, settings, seed, **options)
    with Pool(workers) as pool:
        return search(evaluate, gene_count, settings, seed, mapper=pool.map, **options)
