import math

# pure contact rules; the pymunk shell asks these and applies the answer

LEDGE_RADIUS = 0.01  # m, half-thickness of the ledge a foot stands on (top of every hold)
FOOT_LOST = 0.06  # m a landed foot may slide from where it landed before it has slipped off


def foot_point(hold, foot_radius):
    # where a foot's centre rests when standing on the hold's ledge
    return hold["x"], hold["y"] + LEDGE_RADIUS + foot_radius


def hand_point(hold):
    return hold["x"], hold["y"]


def contact_point(hold, limb, foot_radius):
    """Where a limb's tip sits on a hold: a hand on the hold itself, a foot resting on its ledge."""
    return hand_point(hold) if limb < 2 else foot_point(hold, foot_radius)


def can_grip(tip, tip_speed, hold, c, cooling):
    # a hand grips only inside the hold patch, moving slowly, and not right after a break
    return (hold.get("kind") != "foot" and not cooling and tip_speed <= c["attach_speed"]
            and math.dist(tip, hand_point(hold)) <= hold["r"] + c["hand_tolerance"])


def saturated(force, max_force):
    # pymunk caps the pin's force at max_force, so "at the cap" is the overload signal
    return force >= 0.99 * max_force


def hand_breaks(saturated_run, anchor_error, c, fresh=False):
    # fresh: the grip was made under catch_seconds ago (a catch landing), which may sit at max force longer
    limit = c["catch_saturation_substeps"] if fresh else c["saturation_substeps"]
    return saturated_run >= limit or anchor_error > c["max_anchor_error"]


def foot_pushes(normal_up, c):
    # unilateral support: the ledge may only push the foot upward, within 60 degrees of vertical
    return normal_up >= c["foot_min_normal_y"]


def foot_slipped(tip, landed_at):
    return math.dist(tip, landed_at) > FOOT_LOST
