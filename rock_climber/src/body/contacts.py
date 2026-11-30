"""Pure contact rules: where a tip sits on a hold, and when a grip holds, breaks or slips.

The pymunk shell asks these and applies the answer. A foot stands on a ledge LEDGE_RADIUS metres thick along
the top of every hold.
"""
import math

from src.body.limbs import is_hand

LEDGE_RADIUS = 0.01
FOOT_SLIP_DISTANCE_M = 0.06


def foot_point(hold, foot_radius):
    """Where a foot's centre rests when standing on the hold's ledge."""
    return hold.x, hold.y + LEDGE_RADIUS + foot_radius


def hand_point(hold):
    """Where a hand grips the hold."""
    return hold.x, hold.y


def contact_point(hold, limb, foot_radius):
    """Where a limb's tip sits on a hold: a hand on the hold itself, a foot resting on its ledge."""
    return hand_point(hold) if is_hand(limb) else foot_point(hold, foot_radius)


def can_grip(tip, tip_speed, hold, contact_config, cooling):
    """A hand grips only inside the hold patch, moving slowly, and not right after a break."""
    return (hold.kind != "foot" and not cooling and tip_speed <= contact_config["grip_max_speed_m_per_s"]
            and math.dist(tip, hand_point(hold)) <= hold.radius + contact_config["grip_distance_m"])


def at_force_cap(force, max_force):
    """True when the pin pulls at its force cap, the overload signal (pymunk never exceeds max_force)."""
    return force >= 0.99 * max_force


def hand_breaks(saturated_run, anchor_error, contact_config, fresh=False):
    """True when a grip has sat at its force cap too long or been pulled off its pin.

    `fresh`: the grip was made under catch_seconds ago (a catch landing), which may sit at the cap longer."""
    limit = contact_config["overload_substeps_to_break_catch"] if fresh else contact_config["overload_substeps_to_break"]
    return saturated_run >= limit or anchor_error > contact_config["max_slip_m"]


def foot_pushes(normal_up, contact_config):
    """True when the ledge pushes the foot upward, within foot_min_normal_y of vertical (support is one-sided)."""
    return normal_up >= contact_config["foot_min_upward_push"]


def foot_slipped(tip, landed_at):
    """True once a landed foot has slid off where it landed."""
    return math.dist(tip, landed_at) > FOOT_SLIP_DISTANCE_M
