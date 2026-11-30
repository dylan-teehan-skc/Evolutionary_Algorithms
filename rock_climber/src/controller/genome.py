"""The genome: one number in [0, 1] per gene, mapped linearly onto that gene's physical range.

Each version appends genes to the previous one, so an older champion still decodes in a newer version:
a gene it does not have takes its `neutral` value, which reproduces the older behaviour.
"""
from dataclasses import dataclass, make_dataclass


@dataclass(frozen=True, slots=True)
class Gene:
    name: str
    low: float
    high: float
    meaning: str
    neutral: float | None = None


MOVE_WEIGHTS = [  # decode() rescales these six so they sum to one
    Gene("progress_weight", 0, 1, "prefer moves that bring the torso closer to the current goal"),
    Gene("reach_distance_penalty", 0, 1, "avoid moves where the limb has far to travel"),
    Gene("hold_strength_weight", 0, 1, "prefer strong target holds"),
    Gene("support_strength_weight", 0, 1, "prefer moves that leave the other limbs on strong holds"),
    Gene("next_holds_weight", 0, 1, "prefer stances from which more higher hand holds are in reach"),
    Gene("revisit_penalty", 0, 1, "avoid putting a limb back on a hold it has used before"),
]
MOVE_BONUSES = [
    Gene("hand_move_bonus", 0, 1, "score added to every hand move"),
    Gene("foot_move_bonus", 0, 1, "score added to every foot move"),
    Gene("unloaded_limb_bonus", 0, 1, "prefer moving a limb that carries little weight"),
    Gene("right_side_bias", -1, 1, "positive favours right limbs, negative favours left limbs"),
]
BODY_POSITION = [
    Gene("prepare_shift_m", -0.15, 0.15, "sideways torso shift toward the staying supports before letting go"),
    Gene("reach_lift_m", 0, 0.15, "how far above the current torso the reach pose is searched for"),
    Gene("reach_tilt_rad", -0.35, 0.35, "torso lean toward the side being reached"),
    Gene("prepare_knee_bend_rad", 0, 0.7, "knee bend that lowers the torso before letting go"),
]
SERVO_GAINS = [
    Gene("arm_stiffness", 1, 20, "how hard a free arm is driven toward its target (rad/s per rad)"),
    Gene("arm_smoothing", 0, 2, "how much a free arm's last speed is kept (damping)"),
    Gene("leg_stiffness", 1, 20, "how hard a free leg is driven toward its target (rad/s per rad)"),
    Gene("leg_smoothing", 0, 2, "how much a free leg's last speed is kept (damping)"),
]
TIMING = [
    Gene("prepare_seconds", 0.1, 0.8, "time spent unweighting a limb (or crouching for a jump) before it lets go"),
    Gene("reach_timeout_seconds", 0.3, 1.5, "time a reach may take before it counts as missed"),
]
MOVE_PREFERENCES = [
    Gene("big_hold_weight", 0, 1, "prefer big holds", neutral=0.0),
    Gene("crossing_penalty", 0, 1, "avoid crossing a limb over its partner", neutral=0.0),
    Gene("straight_arm_bonus", 0, 1, "prefer stances where the supporting arms hang straight", neutral=0.0),
    Gene("free_leg_counterbalance", 0, 1, "how far a free leg swings out opposite a hand reach", neutral=0.0),
]
PACE = [
    Gene("settle_seconds", 0.1, 0.6, "wait after each move before choosing the next", neutral=0.3),
    Gene("torso_speed_scale", 0.3, 1.0, "how fast the torso glides between poses", neutral=0.6),
    Gene("release_below_load_fraction", 0.3, 0.9, "a limb lets go only once it carries less than this "
                                                  "fraction of body weight", neutral=0.6),
]
JUMP = [
    Gene("jump_willingness", 0, 1, "0 never jumps; higher makes jump moves score better", neutral=0.0),
    Gene("jump_crouch_m", 0, 0.15, "how far the torso drops below the launch pose before a jump", neutral=0.0),
    Gene("jump_leg_speed", 0.3, 1.0, "leg drive speed as a fraction of full speed", neutral=0.6),
    Gene("jump_release_delay_seconds", 0, 0.3, "wait after the leg drive starts before the hand lets go",
         neutral=0.0),
]
REVISIT_CAP = [
    Gene("revisit_penalty_cap", 1, 10, "how high the revisit penalty may grow", neutral=1.0),
]
FINAL_JUMP_SETUP = [
    Gene("final_jump_foot_bonus_cut", 0, 1, "fraction of the foot move bonus dropped while setting up the "
                                            "final jump", neutral=0.0),
]
FINAL_JUMP_TUNING = [
    Gene("final_jump_crouch_offset_m", -0.15, 0.15, "added to jump_crouch_m for the final jump", neutral=0.0),
    Gene("final_jump_leg_speed_offset", -0.7, 0.7, "added to jump_leg_speed for the final jump", neutral=0.0),
    Gene("final_jump_release_offset_seconds", -0.3, 0.3, "added to jump_release_delay_seconds for the final jump",
         neutral=0.0),
]

_VERSION_ADDS = [MOVE_WEIGHTS + MOVE_BONUSES + BODY_POSITION + SERVO_GAINS + TIMING, MOVE_PREFERENCES + PACE, JUMP,
                 REVISIT_CAP, FINAL_JUMP_SETUP, FINAL_JUMP_TUNING]
GENOME_VERSIONS = {version: sum(_VERSION_ADDS[:version], []) for version in range(1, len(_VERSION_ADDS) + 1)}
GENOME_LENGTH = {version: len(genes) for version, genes in GENOME_VERSIONS.items()}
ALL_GENES = GENOME_VERSIONS[max(GENOME_VERSIONS)]
MOVE_WEIGHT_NAMES = tuple(gene.name for gene in MOVE_WEIGHTS)

ClimbingStyle = make_dataclass("ClimbingStyle", [gene.name for gene in ALL_GENES] + ["version"],
                               frozen=True, slots=True, module=__name__)
ClimbingStyle.__doc__ = "A decoded genome: every gene in its physical units, plus the genome version."


def decode(genes):
    """Map a genome of any version onto a ClimbingStyle."""
    version = next((version for version, length in GENOME_LENGTH.items() if length == len(genes)), None)
    if version is None:
        raise ValueError(f"{len(genes)} genes matches no version {GENOME_LENGTH}")
    values = {gene.name: gene.neutral for gene in ALL_GENES}
    for value, gene in zip(genes, GENOME_VERSIONS[version]):
        values[gene.name] = (1 - value) * gene.low + value * gene.high  # exact at both ends
    total = sum(values[name] for name in MOVE_WEIGHT_NAMES)
    for name in MOVE_WEIGHT_NAMES:
        values[name] = values[name] / total if total > 0 else 1 / len(MOVE_WEIGHT_NAMES)
    return ClimbingStyle(**values, version=version)


def extend(genes, version):
    """Pad a genome to a later version with the genes that reproduce its behaviour (to float round-off)."""
    padding = GENOME_VERSIONS[version][len(genes):]
    return list(genes) + [(gene.neutral - gene.low) / (gene.high - gene.low) for gene in padding]
