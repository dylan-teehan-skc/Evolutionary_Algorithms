"""Joint rate commands: a servo for free limbs, and resolved rates that keep supporting limbs on their holds."""
import math

from src.body.limbs import limb_points, limb_root
from src.numeric import limit_to_range

DAMPING_M2 = 0.02  # damped least squares, used only near a straight limb
SINGULAR_M2 = 0.02
PULL_BACK_PER_S = 5.0
PULL_BACK_MAX_M_PER_S = 0.05  # a drifted contact is nudged back, never crushed


def servo(target, angle, speed, stiffness, smoothing, max_rate):
    """Blend the target correction with the previous speed to damp oscillation."""
    return limit_to_range((stiffness * (target - angle) + smoothing * speed) / (1 + smoothing), -max_rate, max_rate)


def twist_toward(pose, setpoint, gain, max_speed, max_turn):
    """Torso velocity (vx, vy, w) driving the pose to the setpoint, capped in speed and turn rate."""
    dx, dy = setpoint[0] - pose[0], setpoint[1] - pose[1]
    speed = gain * math.hypot(dx, dy)
    scale = min(speed, max_speed) / speed if speed > 0 else 0.0
    turn = limit_to_range(gain * (setpoint[2] - pose[2]), -max_turn, max_turn)
    return gain * dx * scale, gain * dy * scale, turn


def hold_rates(pose, twist, spec, angles, anchor):
    """Joint rates keeping a supporting limb's tip on its anchor while the torso moves with `twist`.

    Every support solved this way describes one rigid torso motion, so the motors never fight."""
    vx, vy, w = twist
    root_x, root_y = limb_root(pose, spec)
    _, tip = limb_points(pose, spec, *angles)
    error_x, error_y = anchor[0] - tip[0], anchor[1] - tip[1]
    error = math.hypot(error_x, error_y)
    pull = min(PULL_BACK_PER_S, PULL_BACK_MAX_M_PER_S / error) if error > 0 else 0.0
    want_x = pull * error_x - (vx - w * (root_y - pose[1]))
    want_y = pull * error_y - (vy + w * (root_x - pose[0]))
    a1 = spec.rest_angle + pose[2] + angles[0]
    a2 = a1 + angles[1]
    upper, lower = _segment_rates(spec, a1, a2, want_x, want_y)
    return upper - w, lower - upper


def _segment_rates(spec, a1, a2, want_x, want_y):
    """Solve for upper and lower segment speeds, with damping near a straight limb."""
    # columns: tip velocity per unit absolute rate of each segment
    ux, uy = -spec.upper_length * math.sin(a1), spec.upper_length * math.cos(a1)
    lx, ly = -spec.lower_length * math.sin(a2), spec.lower_length * math.cos(a2)
    # damped least squares: rates = J^T (J J^T + D I)^-1 want
    det_j = abs(ux * ly - lx * uy)
    d = DAMPING_M2 * max(0.0, 1 - det_j / SINGULAR_M2) ** 2
    m00 = ux ** 2 + lx ** 2 + d
    m01 = ux * uy + lx * ly
    m11 = uy ** 2 + ly ** 2 + d
    det = m00 * m11 - m01 * m01
    y0 = (m11 * want_x - m01 * want_y) / det
    y1 = (-m01 * want_x + m00 * want_y) / det
    upper_rate = ux * y0 + uy * y1
    lower_rate = lx * y0 + ly * y1
    return upper_rate, lower_rate
