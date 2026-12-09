"""Mutation for real-coded genomes."""
from src.numeric import limit_to_range


def mutate(rng, genome, prob, sigma):
    """Gaussian mutation: each gene moves by N(0, sigma) with probability `prob`, clamped back into [0, 1]."""
    return [limit_to_range(gene + rng.gauss(0, sigma), 0.0, 1.0) if rng.random() < prob else gene for gene in genome]
