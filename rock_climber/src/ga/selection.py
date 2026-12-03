"""Parent selection."""


def tournament(rng, population, scores, size):
    """Pick `size` genomes at random (with replacement); the fittest one becomes a parent."""
    contestants = rng.choices(range(len(population)), k=size)
    return population[max(contestants, key=lambda i: scores[i])]
