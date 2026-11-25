# Nested genome: each version appends genes to the one before, so a V1 champion is a point in V2's space.
# Genes live in [0,1] and map linearly onto (low, high); the GA never sees physical units.

V1 = [
    # 0-5 move-scoring weights, normalised to shares of one
    ("w_progress", 0, 1), ("w_distance", 0, 1), ("w_capacity", 0, 1),
    ("w_support", 0, 1), ("w_future", 0, 1), ("w_revisit", 0, 1),
    # 6-9 preferences added to a move's score
    ("hand_pref", 0, 1), ("foot_pref", 0, 1), ("low_load_pref", 0, 1), ("lr_bias", -1, 1),
    # 10-13 body positioning: m, m, rad, rad
    ("shift", -0.15, 0.15), ("lift", 0, 0.15), ("tilt", -0.35, 0.35), ("crouch", 0, 0.7),
    # 14-17 servo gains: rad/s per rad, rad/s per rad/s
    ("arm_kp", 1, 20), ("arm_kd", 0, 2), ("leg_kp", 1, 20), ("leg_kd", 0, 2),
    # 18-19 timing: s
    ("prep_time", 0.1, 0.8), ("reach_time", 0.3, 1.5),
]
V2 = V1 + [
    ("w_hold_size", 0, 1), ("w_crossing", 0, 1), ("arm_extension_pref", 0, 1), ("counterbalance", 0, 1),
    ("stabilise_time", 0.1, 0.6), ("speed_scale", 0.3, 1.0), ("release_load", 0.3, 0.9),
]
V3 = V2 + [("dyno_trigger", 0, 1), ("crouch_amp", 0, 0.15), ("leg_speed", 0.3, 1.0), ("release_delay", 0, 0.3)]
V4 = V3 + [("revisit_cap", 1, 10)]  # how high the revisit penalty may grow (V3: capped at 1, after 2 visits)

V5 = V4 + [("final_setup_foot_reduction", 0, 1)]
V6 = V5 + [("final_crouch_offset", -0.15, 0.15), ("final_leg_speed_offset", -0.7, 0.7),
           ("final_release_offset", -0.3, 0.3)]

LAYOUT = {1: V1, 2: V2, 3: V3, 4: V4, 5: V5, 6: V6}
SIZES = {v: len(layout) for v, layout in LAYOUT.items()}

# what an earlier version uses where a later one has a gene; the extra genes are off (0) or these values
DEFAULTS = {
    "w_hold_size": 0.0, "w_crossing": 0.0, "arm_extension_pref": 0.0, "counterbalance": 0.0,
    "stabilise_time": 0.3, "speed_scale": 0.6, "release_load": 0.6,  # release_load: fraction of body weight
    "dyno_trigger": 0.0, "crouch_amp": 0.0, "leg_speed": 0.6, "release_delay": 0.0,
    "revisit_cap": 1.0,
    "final_setup_foot_reduction": 0.0,
    "final_crouch_offset": 0.0, "final_leg_speed_offset": 0.0, "final_release_offset": 0.0,
}
WEIGHTS = ("w_progress", "w_distance", "w_capacity", "w_support", "w_future", "w_revisit")


def decode(genes):
    version = next((v for v, n in SIZES.items() if n == len(genes)), None)
    if version is None:
        raise ValueError(f"{len(genes)} genes matches no version {SIZES}")
    p = dict(DEFAULTS, version=version)
    for g, (name, lo, hi) in zip(genes, LAYOUT[version]):
        p[name] = (1 - g) * lo + g * hi  # exact at both ends
    total = sum(p[w] for w in WEIGHTS)
    for w in WEIGHTS:
        p[w] = p[w] / total if total > 0 else 1 / len(WEIGHTS)
    return p


def _gene_for(value, lo, hi):
    return (value - lo) / (hi - lo)


def extend(genes, version):
    # pad a genome to a later version with the genes that reproduce its behaviour (to float round-off)
    out = list(genes)
    for name, lo, hi in LAYOUT[version][len(genes):]:
        out.append(_gene_for(DEFAULTS[name], lo, hi))
    return out
