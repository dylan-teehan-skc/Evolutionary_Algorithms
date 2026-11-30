import math
from src.numeric import clamp


def flow_score(run, checkpoint_count, fastest_finish=False):
    finish = run["finish"] or {}
    top_time = finish.get("top_time")
    completed = run["end"] == "top"
    checkpoints = run["checkpoint_times"]
    milestone = len(checkpoints) + len(finish.get("catches", []))
    elapsed = top_time if top_time is not None else (
        run["trace"][-1]["t"] if completed else checkpoints[-1] if checkpoints else run["seconds"])
    quality = 0.5 * (1 - elapsed / run["seconds"]) + 0.5 * (1 - run["one_hand_seconds"] / run["seconds"])
    if completed and fastest_finish:
        quality = 1 - elapsed / run["seconds"]
    tier = checkpoint_count + finish.get("jumps", 0) + 1 if completed else milestone
    return tier + 0.99 * quality

# pure fitness: F = N + 0.8 P + 0.19 Q (N verified checkpoints, P partial progress, Q quality, each P, Q in [0,1]),
# so one more checkpoint always outweighs any amount of partial progress or efficiency


def supported(frame):
    placed = frame["placed"]
    return (placed[0] is not None or placed[1] is not None) and sum(h is not None for h in placed) >= 2


def checkpoint_step(frame, checkpoints, cfg, times, since):
    if len(times) == len(checkpoints):
        return None
    x, y, radius = checkpoints[len(times)]
    if (math.dist(frame["torso"], (x, y)) > radius or not supported(frame)
            or frame["speed"] > cfg["max_speed"]):
        return None
    t = frame["t"]
    since = t if since is None else since
    if t - since >= cfg["hold_seconds"] - 1e-9:
        times.append(t)
        return None
    return since


def verified(trace, checkpoints, cfg):
    times, since = [], None
    for frame in trace:
        if len(times) == len(checkpoints):
            break
        since = checkpoint_step(frame, checkpoints, cfg, times, since)
    return times


def finish_grip(since, frame, hold, duration):
    t = frame["t"]
    for hand, placed in enumerate(frame["placed"][:2]):
        if placed != hold:
            since[hand] = None
        elif since[hand] is None:
            since[hand] = t
    return any(start is not None and t - start >= duration - 1e-9 for start in since)


def partial(trace, checkpoints, done, start):
    # best supported approach toward the next checkpoint after the last verified one, as a fraction of the gap
    n = len(done)
    if n == len(checkpoints):
        return 0.0
    origin = start if n == 0 else checkpoints[n - 1][:2]
    target = checkpoints[n][:2]
    gap = math.dist(origin, target)
    after = done[-1] if done else -1.0
    best = gap
    for f in trace:
        if f["t"] >= after and supported(f):
            best = min(best, math.dist(f["torso"], target))
    return clamp((gap - best) / gap, 0.0, 1.0) if gap > 0 else 0.0


def quality(run, checkpoints, cfg, done):
    # efficiency of a climb that got somewhere and did not fall: low motor work, few broken grips, quick finish
    if not done or run["end"] == "fall":
        return 0.0
    work = 1 - min(1.0, run["work"] / cfg["work_ref"])
    breaks = 1 - min(1.0, run["breaks"] / cfg["break_ref"])
    finish = 1 - done[-1] / run["seconds"] if len(done) == len(checkpoints) else 0.0
    if run.get("finish") is not None:
        caught = run["finish"].get("top_time") or (_catches(run["finish"]) or [None])[-1]
        finish = 0.0 if caught is None else 1 - caught / run["seconds"]
    return (work + breaks + finish) / 3


def score(run, checkpoints, cfg):
    trace = run["trace"]
    if run["end"] == "non_finite" or not trace:
        return 0.0
    done = verified(trace, checkpoints, cfg)
    p = partial(trace, checkpoints, done, trace[0]["torso"])
    finish = run.get("finish")
    bonus = 0.0
    if finish is not None:
        # +1 per jump caught, +2 for the top (FINISH); under 0.3 of shaping between them, so a catch always wins
        caught = len(_catches(finish))
        bonus = caught
        if caught:
            bonus += 0.15 * min(1.0, finish.get("supported_rise_after_catch", 0.0) / 0.6)
        if finish.get("top_time") is not None:
            bonus += 2.0
        elif caught < finish.get("jumps", 1) and finish.get("closest") is not None:
            bonus += 0.15 * max(0.0, 1 - finish["closest"] / 0.6)
    return len(done) + 0.8 * p + 0.19 * quality(run, checkpoints, cfg, done) + bonus + speed(run, checkpoints, done)


SPEED = 0.5  # all speed credit together; under one checkpoint, so progress always outweighs pace


def speed(run, checkpoints, done):
    # each verified checkpoint earns a share for how early it was verified: the same climb done faster scores higher,
    # and one more checkpoint never lowers it (shares only add). The genome is shared by the whole wall, so without
    # this evolution traded a slow start for progress higher up until the time limit blocked further progress.
    return SPEED * sum(1 - t / run["seconds"] for t in done) / len(checkpoints)


def _catches(finish):
    # catch times of the jumps; runs saved before multi-jump walls only stored the one catch as "time"
    return finish.get("catches", [] if finish.get("time") is None else [finish["time"]])

