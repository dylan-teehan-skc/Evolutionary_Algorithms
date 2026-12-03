"""How the GA scores genomes. The climbing fitness function itself lives in src/scoring/fitness.py."""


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
