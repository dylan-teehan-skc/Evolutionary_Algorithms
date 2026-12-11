"""Fitness = verified checkpoints + jumps caught + 2 for pressing FINISH
          + 0.8 × progress toward the next checkpoint + 0.19 × climb quality
          + up to 0.5 for reaching checkpoints early
          + up to 0.15 each for rising after a catch and nearly catching the next jump.
"""
import math

from src.numeric import limit_to_range

PARTIAL_CREDIT = 0.8
QUALITY_CREDIT = 0.19
FINISH_CREDIT = 2.0
SPEED_CREDIT = 0.5
SHAPING_CREDIT = 0.15
SHAPING_DISTANCE_M = 0.6


def score(run, checkpoints, fitness_config):
    trace = run["trace"]
    if run["end"] == "non_finite" or not trace:
        return 0.0
    times = verified_checkpoint_times(trace, checkpoints, fitness_config)
    total = len(times)
    total += PARTIAL_CREDIT * partial_progress(trace, checkpoints, times, trace[0]["torso"])
    total += QUALITY_CREDIT * climb_quality(run, fitness_config, times)
    total += jump_bonus(run["finish"])
    total += speed_credit(run, checkpoints, times)
    return total


def supported(frame):
    """At least one hand and two limbs in total are on holds."""
    placed = frame["placed"]
    has_hand = placed[0] is not None or placed[1] is not None
    contact_count = sum(hold is not None for hold in placed)
    return has_hand and contact_count >= 2


def checkpoint_step(frame, checkpoints, fitness_config, times, since):
    """Count a checkpoint once the climber stays inside it, supported and slow enough."""
    if len(times) == len(checkpoints):
        return None
    x, y, radius = checkpoints[len(times)]
    outside = math.dist(frame["torso"], (x, y)) > radius
    too_fast = frame["speed"] > fitness_config["checkpoint_max_speed_m_per_s"]
    if outside or too_fast or not supported(frame):
        return None
    t = frame["t"]
    if since is None:
        since = t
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
    next_index = len(checkpoint_times)
    origin = checkpoints[next_index - 1][:2] if checkpoint_times else start
    target = checkpoints[next_index][:2]
    gap = math.dist(origin, target)
    if gap == 0:
        return 0.0
    after = checkpoint_times[-1] if checkpoint_times else -1.0
    closest = gap
    for frame in trace:
        if frame["t"] >= after and supported(frame):
            closest = min(closest, math.dist(frame["torso"], target))
    return limit_to_range((gap - closest) / gap, 0.0, 1.0)


def climb_quality(run, fitness_config, checkpoint_times):
    """Efficiency of a climb that got somewhere without falling: low motor work, few broken grips, an early catch."""
    if not checkpoint_times or run["end"] == "fall":
        return 0.0
    work = 1 - min(1.0, run["work"] / fitness_config["work_for_no_credit_j"])
    breaks = 1 - min(1.0, run["breaks"] / fitness_config["breaks_for_no_credit"])
    jumps = run["finish"]
    last_success = jumps["catches"][-1] if jumps["catches"] else None
    if jumps["top_time"]:
        last_success = jumps["top_time"]
    early = 0.0 if last_success is None else 1 - last_success / run["seconds"]
    return (work + breaks + early) / 3


def speed_credit(run, checkpoints, checkpoint_times):
    """Earlier checkpoints earn more credit."""
    return SPEED_CREDIT * sum(1 - t / run["seconds"] for t in checkpoint_times) / len(checkpoints)


def jump_bonus(jumps):
    caught = len(jumps["catches"])
    bonus = caught
    if caught:
        bonus += SHAPING_CREDIT * min(1.0, jumps["supported_rise_after_catch"] / SHAPING_DISTANCE_M)
    if jumps["top_time"] is not None:
        bonus += FINISH_CREDIT
    elif caught < jumps["jumps"] and jumps["closest"] is not None:
        bonus += SHAPING_CREDIT * max(0.0, 1 - jumps["closest"] / SHAPING_DISTANCE_M)
    return bonus
