# Go-Explore-style resumed stages (Ecoffet et al. 2021, "first return, then explore"): besides the full climb, each
# genome also climbs short sections that start right after catching jump k, so every genome practises the late wall
# every evaluation, not only the few that survive ~6 minutes of climbing. Pure: route dicts in, route dicts out.
from src.walls.wall_builder import _catch_stance
from src.numeric import clamp


def stage_routes(raw, specs, foot_radius, ks, seconds):
    # one resume route per k (jumps already caught): start in the setter's catch stance on jump k, keep only the
    # checkpoints above jump k's gate, shift the later gates down to match
    out = []
    for k in ks:
        gate = raw["jump_gates"][k - 1]
        start = _catch_stance(specs, foot_radius, raw["holds"], raw["dynos"][k - 1])
        if start is None:
            raise ValueError(f"no catch stance after {raw['dynos'][k - 1]}")
        out.append(dict(raw, name=f"{raw['name']}_after_{raw['dynos'][k - 1]}", seconds=seconds, caught=k, start=start,
                        checkpoints=raw["checkpoints"][gate:], jump_gates=[max(0, g - gate) for g in raw["jump_gates"]]))
    return out


def stage_progress(stage_score, stage):
    # fraction of what the stage offers that this run earned: its checkpoints, the jumps left, FINISH (+2), and up to
    # 2 points of partial credit. The k jumps it starts with count as caught in the score, so they are taken off.
    k = stage["caught"]
    most = len(stage["checkpoints"]) + len(stage["dynos"]) - k + 2 + 2
    return clamp((stage_score - k) / most, 0.0, 1.0)


def staged(full, progress, weight):
    # selection score: the full climb plus at most `weight` (< 1 jump) for the mean stage progress
    return full + weight * sum(progress) / max(1, len(progress))
