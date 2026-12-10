"""Pure contact rules: where a tip sits on a hold, and when a grip holds, breaks or slips.

The pymunk shell asks these and applies the answer. A foot stands on a ledge LEDGE_RADIUS metres thick along
the top of every hold.
"""
import math
from dataclasses import dataclass

from src.body.limbs import is_hand

LEDGE_RADIUS = 0.01
FOOT_SLIP_DISTANCE_M = 0.06
FORCE_CAP_FRACTION = 0.99  # pymunk never exceeds max_force, so "at the cap" means within 1% of it


@dataclass(frozen=True, slots=True)
class ContactRules:
    """The `contacts` section of config.yaml."""
    grip_distance_m: float
    grip_max_speed_m_per_s: float
    overload_substeps_to_break: int
    overload_substeps_to_break_catch: int
    catch_window_seconds: float
    max_slip_m: float
    regrip_delay_seconds: float
    foot_friction: float
    foot_min_upward_push: float


def foot_point(hold, foot_radius):
    """Where a foot's centre rests when standing on the hold's ledge."""
    return hold.x, hold.y + LEDGE_RADIUS + foot_radius


def hand_point(hold):
    """Where a hand grips the hold."""
    return hold.x, hold.y


def contact_point(hold, limb, foot_radius):
    """Where a limb's tip sits on a hold: a hand on the hold itself, a foot resting on its ledge."""
    return hand_point(hold) if is_hand(limb) else foot_point(hold, foot_radius)


def can_grip(tip, tip_speed_m_per_s, hold, rules, is_cooling_down):
    """A hand grips only inside the hold patch, moving slowly, and not right after a break."""
    return (not hold.is_foot_only and not is_cooling_down and tip_speed_m_per_s <= rules.grip_max_speed_m_per_s
            and math.dist(tip, hand_point(hold)) <= hold.radius + rules.grip_distance_m)


def at_force_cap(force, max_force):
    """True when the pin pulls at its force cap, the overload signal."""
    return force >= FORCE_CAP_FRACTION * max_force


def hand_breaks(saturated_substeps, anchor_error_m, rules, is_fresh_catch=False):
    """True when a grip has sat at its force cap too long or been pulled off its pin.

    `is_fresh_catch`: the grip was made under catch_window_seconds ago, so it may sit at the cap longer."""
    limit = rules.overload_substeps_to_break_catch if is_fresh_catch else rules.overload_substeps_to_break
    return saturated_substeps >= limit or anchor_error_m > rules.max_slip_m


def foot_pushes(normal_up, min_upward_push):
    """True when the ledge pushes the foot upward, at least min_upward_push of a vertical push (support is one-sided)."""
    return normal_up >= min_upward_push


def foot_slipped(tip, landed_at):
    """True once a landed foot has slid off where it landed."""
    return math.dist(tip, landed_at) > FOOT_SLIP_DISTANCE_M
