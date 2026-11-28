# Quality-diversity archive (MAP-Elites, Mouret & Clune 2015): keep the best climber in each cell of
# (jumps caught, band of the highest supported torso height), not only the best overall, so a climber that stands
# higher under a jump it can't yet catch (a stepping stone the score barely rewards) survives as a parent. Pure.
from src.scoring.fitness import supported

BAND = 0.2  # m per height band


def cell(run):
    finish = run.get("finish") or {}
    top = max((f["torso"][1] for f in run["trace"] if supported(f)), default=0.0)
    return len(finish.get("catches", [])), int(top / BAND)


def insert(archive, genome, score, where):
    # archive: {cell: (score, genome)}. True when the genome is kept (new cell, or better than the cell's climber)
    if where in archive and archive[where][0] >= score:
        return False
    archive[where] = (score, list(genome))
    return True
