"""Mutation for real-coded genomes."""


def mutate(rng, genome, prob, sigma):
    """Gaussian mutation: each gene moves by N(0, sigma) with probability `prob`, clamped back into [0, 1]."""
    return [min(1.0, max(0.0, gene + rng.gauss(0, sigma))) if rng.random() < prob else gene for gene in genome]
