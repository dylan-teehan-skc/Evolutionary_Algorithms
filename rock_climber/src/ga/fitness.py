"""Fitness of one climb on the dyno wall, and how the GA caches and archives scores.

score = verified checkpoints + jumps caught + 2 for pressing FINISH
        + 0.8 x partial progress to the next checkpoint + 0.19 x quality + up to 0.5 speed credit
        + up to 0.15 each for rising after a catch and for nearly catching the next jump (scaled over 0.6 m).
Partial progress, quality, speed and shaping together stay under 1, so one more checkpoint or jump always wins.
"""
import math

from src.numeric import limit_to_range

PARTIAL_CREDIT = 0.8
QUALITY_CREDIT = 0.19
FINISH_CREDIT = 2.0
SPEED_CREDIT = 0.5
SHAPING_CREDIT = 0.15
SHAPING_DISTANCE_M = 0.6


def supported(frame):
    """At least one hand and two limbs in total are on holds."""
    placed = frame["placed"]
    return (placed[0] is not None or placed[1] is not None) and sum(hold is not None for hold in placed) >= 2


def checkpoint_step(frame, checkpoints, fitness_config, times, since):
    """Advance checkpoint verification by one trace frame; appends to `times` and returns the new hold start.

    A checkpoint counts once the torso has stayed inside it, supported and slow, for hold_seconds."""
    if len(times) == len(checkpoints):
        return None
    x, y, radius = checkpoints[len(times)]
    if (math.dist(frame["torso"], (x, y)) > radius or not supported(frame)
            or frame["speed"] > fitness_config["checkpoint_max_speed_m_per_s"]):
        return None
    t = frame["t"]
    since = t if since is None else since
    if t - since >= fitness_config["checkpoint_hold_seconds"] - 1e-9:
        times.append(t)
        return None
    return since


def verified_checkpoint_times(trace, checkpoints, fitness_config):
    """Times at which each checkpoint was verified, in order."""
    times, since = [], None
    for frame in trace:
        if len(times) == len(checkpoints):
            break
        since = checkpoint_step(frame, checkpoints, fitness_config, times, since)
    return times


def finish_grip(since, frame, hold_id, duration):
    """True once either hand has held `hold_id` for `duration`; `since` tracks when each hand took it."""
    t = frame["t"]
    for hand, placed in enumerate(frame["placed"][:2]):
        if placed != hold_id:
            since[hand] = None
        elif since[hand] is None:
            since[hand] = t
    return any(start is not None and t - start >= duration - 1e-9 for start in since)


def partial_progress(trace, checkpoints, checkpoint_times, start):
    """Best supported approach toward the next unverified checkpoint, as a fraction of the gap to it."""
    if len(checkpoint_times) == len(checkpoints):
        return 0.0
    origin = start if not checkpoint_times else checkpoints[len(checkpoint_times) - 1][:2]
    target = checkpoints[len(checkpoint_times)][:2]
    gap = math.dist(origin, target)
    after = checkpoint_times[-1] if checkpoint_times else -1.0
    closest = gap
    for frame in trace:
        if frame["t"] >= after and supported(frame):
            closest = min(closest, math.dist(frame["torso"], target))
    return limit_to_range((gap - closest) / gap, 0.0, 1.0) if gap > 0 else 0.0


def climb_quality(run, fitness_config, checkpoint_times):
    """Efficiency of a climb that got somewhere without falling: low motor work, few broken grips, an early catch."""
    if not checkpoint_times or run["end"] == "fall":
        return 0.0
    work = 1 - min(1.0, run["work"] / fitness_config["work_for_no_credit_j"])
    breaks = 1 - min(1.0, run["breaks"] / fitness_config["breaks_for_no_credit"])
    jumps = run["finish"]
    last_success = jumps["top_time"] or (jumps["catches"] or [None])[-1]
    early = 0.0 if last_success is None else 1 - last_success / run["seconds"]
    return (work + breaks + early) / 3


def speed_credit(run, checkpoints, checkpoint_times):
    """Each verified checkpoint earns a share for how early it was verified, so the same climb done faster scores more."""
    return SPEED_CREDIT * sum(1 - t / run["seconds"] for t in checkpoint_times) / len(checkpoints)


def jump_bonus(jumps):
    """+1 per jump caught and +2 for pressing FINISH, plus shaping for rising after a catch or nearly catching."""
    caught = len(jumps["catches"])
    bonus = caught
    if caught:
        bonus += SHAPING_CREDIT * min(1.0, jumps["supported_rise_after_catch"] / SHAPING_DISTANCE_M)
    if jumps["top_time"] is not None:
        bonus += FINISH_CREDIT
    elif caught < jumps["jumps"] and jumps["closest"] is not None:
        bonus += SHAPING_CREDIT * max(0.0, 1 - jumps["closest"] / SHAPING_DISTANCE_M)
    return bonus


def score(run, checkpoints, fitness_config):
    """Fitness of one run (run_episode's result); 0 for a run that went non-finite or has no trace."""
    trace = run["trace"]
    if run["end"] == "non_finite" or not trace:
        return 0.0
    checkpoint_times = verified_checkpoint_times(trace, checkpoints, fitness_config)
    progress = partial_progress(trace, checkpoints, checkpoint_times, trace[0]["torso"])
    return (len(checkpoint_times) + PARTIAL_CREDIT * progress
            + QUALITY_CREDIT * climb_quality(run, fitness_config, checkpoint_times) + jump_bonus(run["finish"])
            + speed_credit(run, checkpoints, checkpoint_times))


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
