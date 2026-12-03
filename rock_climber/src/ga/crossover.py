"""Crossover for real-coded genomes."""


def blend(rng, parent_a, parent_b):
    """Arithmetic crossover: one random weight per gene; the two children mirror each other."""
    child_a, child_b = [], []
    for gene_a, gene_b in zip(parent_a, parent_b):
        weight = rng.random()
        child_a.append(weight * gene_a + (1 - weight) * gene_b)
        child_b.append((1 - weight) * gene_a + weight * gene_b)
    return child_a, child_b
