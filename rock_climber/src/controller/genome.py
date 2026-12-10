"""The genome: 36 numbers in [0, 1], one per gene, each mapped linearly onto that gene's physical range."""
from dataclasses import dataclass, make_dataclass


@dataclass(frozen=True, slots=True)
class Gene:
    name: str
    low: float
    high: float
    meaning: str


MOVE_WEIGHTS = [  # decode() rescales these six so they sum to one
    Gene("progress_weight", 0, 1, "Move the torso toward the goal"),
    Gene("reach_distance_penalty", 0, 1, "Prefer shorter reaches"),
    Gene("hold_strength_weight", 0, 1, "Prefer stronger target holds"),
    Gene("support_strength_weight", 0, 1, "Keep weight on stronger supports"),
    Gene("next_holds_weight", 0, 1, "Leave higher holds within reach"),
    Gene("revisit_penalty", 0, 1, "Avoid holds this limb has already used"),
]

MOVE_BONUSES = [
    Gene("hand_move_bonus", 0, 1, "Prefer hand moves"),
    Gene("foot_move_bonus", 0, 1, "Prefer foot moves"),
    Gene("unloaded_limb_bonus", 0, 1, "Move the limb carrying less weight"),
    Gene("right_side_bias", -1, 1, "Positive favours right, negative favours left"),
]

BODY_POSITION = [
    Gene("prepare_shift_m", -0.15, 0.15, "Shift toward the remaining supports before release"),
    Gene("reach_lift_m", 0, 0.15, "Raise the torso for a reach"),
    Gene("reach_tilt_rad", -0.35, 0.35, "Lean toward the target"),
    Gene("prepare_knee_bend_rad", 0, 0.7, "Bend the knees before release"),
]

SERVO_GAINS = [
    Gene("arm_stiffness", 1, 20, "Drive a free arm toward its target"),
    Gene("arm_smoothing", 0, 2, "Keep part of the previous arm speed"),
    Gene("leg_stiffness", 1, 20, "Drive a free leg toward its target"),
    Gene("leg_smoothing", 0, 2, "Keep part of the previous leg speed"),
]

TIMING = [
    Gene("prepare_seconds", 0.1, 0.8, "Time to unload a limb or crouch"),
    Gene("reach_timeout_seconds", 0.3, 1.5, "Time allowed to reach a hold"),
]

MOVE_PREFERENCES = [
    Gene("big_hold_weight", 0, 1, "Prefer larger holds"),
    Gene("crossing_penalty", 0, 1, "Avoid crossing the other hand or foot"),
    Gene("straight_arm_bonus", 0, 1, "Prefer straight supporting arms"),
    Gene("free_leg_counterbalance", 0, 1, "Swing a free leg opposite a hand reach"),
]

PACE = [
    Gene("settle_seconds", 0.1, 0.6, "Pause between moves"),
    Gene("torso_speed_scale", 0.3, 1.0, "Scale torso travel speed"),
    Gene("release_below_load_fraction", 0.3, 0.9, "Release below this fraction of body weight"),
]

JUMP = [
    Gene("jump_willingness", 0, 1, "Zero disables jumps, higher values favour them"),
    Gene("jump_crouch_m", 0, 0.15, "Lower the torso before launch"),
    Gene("jump_leg_speed", 0.3, 1.0, "Fraction of full leg drive speed"),
    Gene("jump_release_delay_seconds", 0, 0.3, "Wait before releasing the jumping hand"),
]

REVISIT_CAP = [
    Gene("revisit_penalty_cap", 1, 10, "Limit the penalty for repeated visits"),
]

FINAL_JUMP_SETUP = [
    Gene("final_jump_foot_bonus_cut", 0, 1, "Reduce the foot bonus before the final jump"),
]

FINAL_JUMP_TUNING = [
    Gene("final_jump_crouch_offset_m", -0.15, 0.15, "Adjust final crouch depth"),
    Gene("final_jump_leg_speed_offset", -0.7, 0.7, "Adjust final leg drive speed"),
    Gene("final_jump_release_offset_seconds", -0.3, 0.3, "Adjust final release delay"),
]

# Saved genomes use this order.
GENES = (MOVE_WEIGHTS + MOVE_BONUSES + BODY_POSITION + SERVO_GAINS + TIMING + MOVE_PREFERENCES + PACE + JUMP
         + REVISIT_CAP + FINAL_JUMP_SETUP + FINAL_JUMP_TUNING)
MOVE_WEIGHT_NAMES = tuple(gene.name for gene in MOVE_WEIGHTS)

ClimbingStyle = make_dataclass("ClimbingStyle", [gene.name for gene in GENES], frozen=True, slots=True, module=__name__)
ClimbingStyle.__doc__ = "A decoded genome: every gene in its physical units."


def decode(genome):
    """Map a genome onto a ClimbingStyle."""
    if len(genome) != len(GENES):
        raise ValueError(f"a genome has {len(GENES)} genes, got {len(genome)}")
    values = {gene.name: (1 - value) * gene.low + value * gene.high for value, gene in zip(genome, GENES)}
    total = sum(values[name] for name in MOVE_WEIGHT_NAMES)
    for name in MOVE_WEIGHT_NAMES:
        values[name] = values[name] / total if total > 0 else 1 / len(MOVE_WEIGHT_NAMES)
    return ClimbingStyle(**values)
