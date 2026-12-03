"""Initialisation: a random population of genomes, each gene uniform in [0, 1]."""


def initialise(rng, size, gene_count):
    return [[rng.random() for _ in range(gene_count)] for _ in range(size)]
