"""Fitness of one climb on the dyno wall.

score = verified checkpoints + jumps caught + 2 for pressing FINISH
        + 0.8 x partial progress to the next checkpoint + 0.19 x quality + speed credit + small shaping bonuses.
Partial progress, quality, speed and shaping together stay under 1, so one more checkpoint or jump always wins.
"""
import math

from src.numeric import clamp

SPEED_CREDIT = 0.5  # all speed credit together
SHAPING_CREDIT = 0.15  # most each shaping bonus (rise after a catch, near miss of a jump) can add
SHAPING_DISTANCE_M = 0.6  # rise or miss distance at which a shaping bonus is full or zero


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
            or frame["speed"] > fitness_config["max_speed"]):
        return None
    t = frame["t"]
    since = t if since is None else since
    if t - since >= fitness_config["hold_seconds"] - 1e-9:
        times.append(t)
        return None
    return since


def verified(trace, checkpoints, fitness_config):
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


def partial(trace, checkpoints, done, start):
    """Best supported approach toward the next unverified checkpoint, as a fraction of the gap to it."""
    if len(done) == len(checkpoints):
        return 0.0
    origin = start if not done else checkpoints[len(done) - 1][:2]
    target = checkpoints[len(done)][:2]
    gap = math.dist(origin, target)
    after = done[-1] if done else -1.0
    closest = gap
    for frame in trace:
        if frame["t"] >= after and supported(frame):
            closest = min(closest, math.dist(frame["torso"], target))
    return clamp((gap - closest) / gap, 0.0, 1.0) if gap > 0 else 0.0


def quality(run, fitness_config, done):
    """Efficiency of a climb that got somewhere without falling: low motor work, few broken grips, an early catch."""
    if not done or run["end"] == "fall":
        return 0.0
    work = 1 - min(1.0, run["work"] / fitness_config["work_ref"])
    breaks = 1 - min(1.0, run["breaks"] / fitness_config["break_ref"])
    jumps = run["finish"]
    last_success = jumps["top_time"] or (jumps["catches"] or [None])[-1]
    early = 0.0 if last_success is None else 1 - last_success / run["seconds"]
    return (work + breaks + early) / 3


def speed(run, checkpoints, done):
    """Each verified checkpoint earns a share for how early it was verified, so the same climb done faster scores more."""
    return SPEED_CREDIT * sum(1 - t / run["seconds"] for t in done) / len(checkpoints)


def jump_bonus(jumps):
    """+1 per jump caught and +2 for pressing FINISH, plus shaping for rising after a catch or nearly catching."""
    caught = len(jumps["catches"])
    bonus = caught
    if caught:
        bonus += SHAPING_CREDIT * min(1.0, jumps["supported_rise_after_catch"] / SHAPING_DISTANCE_M)
    if jumps["top_time"] is not None:
        bonus += 2.0
    elif caught < jumps["jumps"] and jumps["closest"] is not None:
        bonus += SHAPING_CREDIT * max(0.0, 1 - jumps["closest"] / SHAPING_DISTANCE_M)
    return bonus


def score(run, checkpoints, fitness_config):
    trace = run["trace"]
    if run["end"] == "non_finite" or not trace:
        return 0.0
    done = verified(trace, checkpoints, fitness_config)
    progress = partial(trace, checkpoints, done, trace[0]["torso"])
    return (len(done) + 0.8 * progress + 0.19 * quality(run, fitness_config, done) + jump_bonus(run["finish"])
            + speed(run, checkpoints, done))
