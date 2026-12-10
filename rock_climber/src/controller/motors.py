"""Joint rate commands: a servo for free limbs, and resolved rates that keep supporting limbs on their holds."""
import math

from src.body.limbs import limb_points, limb_root
from src.numeric import limit_to_range

DAMPING_M2 = 0.02  # damped least squares, used only near a straight limb
SINGULAR_M2 = 0.02
PULL_BACK_PER_S = 5.0
PULL_BACK_MAX_M_PER_S = 0.05  # a drifted contact is nudged back, never crushed


def servo(target, angle, speed, stiffness, smoothing, max_rate):
    """Velocity command toward a joint target, capped at the motor's rate.

    The motors are velocity sources, so `speed` is last tick's command and the textbook PD form oscillates for
    smoothing >= 1; blending in the current speed instead is stable for any smoothing >= 0."""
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
    root_velocity = _root_velocity(pose, twist, spec)
    pull_x, pull_y = _pull_back(pose, spec, angles, anchor)
    tip_velocity = (pull_x - root_velocity[0], pull_y - root_velocity[1])  # relative to the moving limb root
    upper_rate, lower_rate = _segment_rates(_tip_jacobian(pose, spec, angles), tip_velocity)
    turn = twist[2]
    # segment rates are absolute; joint rates are relative to the segment before
    return upper_rate - turn, lower_rate - upper_rate


def _root_velocity(pose, twist, spec):
    """Velocity of the shoulder or hip when the torso moves with `twist`."""
    vx, vy, turn = twist
    root_x, root_y = limb_root(pose, spec)
    return vx - turn * (root_y - pose[1]), vy + turn * (root_x - pose[0])


def _pull_back(pose, spec, angles, anchor):
    """A slow tip velocity back toward the anchor, correcting any drift."""
    _, tip = limb_points(pose, spec, *angles)
    error_x, error_y = anchor[0] - tip[0], anchor[1] - tip[1]
    error = math.hypot(error_x, error_y)
    pull = min(PULL_BACK_PER_S, PULL_BACK_MAX_M_PER_S / error) if error > 0 else 0.0
    return pull * error_x, pull * error_y


def _tip_jacobian(pose, spec, angles):
    """((dx/d upper, dx/d lower), (dy/d upper, dy/d lower)): tip velocity per unit absolute rate of each segment."""
    upper_angle = spec.rest_angle + pose[2] + angles[0]
    lower_angle = upper_angle + angles[1]
    return ((-spec.upper_length * math.sin(upper_angle), -spec.lower_length * math.sin(lower_angle)),
            (spec.upper_length * math.cos(upper_angle), spec.lower_length * math.cos(lower_angle)))


def _damping(jacobian):
    """Zero for a well bent limb, rising to DAMPING_M2 as the limb straightens (the jacobian goes singular)."""
    (j00, j01), (j10, j11) = jacobian
    det_j = abs(j00 * j11 - j01 * j10)
    return DAMPING_M2 * max(0.0, 1 - det_j / SINGULAR_M2) ** 2


def _segment_rates(jacobian, tip_velocity):
    """Damped least squares: rates = J^T (J J^T + d I)^-1 tip_velocity."""
    (j00, j01), (j10, j11) = jacobian
    want_x, want_y = tip_velocity
    d = _damping(jacobian)
    m00 = j00 ** 2 + j01 ** 2 + d
    m01 = j00 * j10 + j01 * j11
    m11 = j10 ** 2 + j11 ** 2 + d
    det = m00 * m11 - m01 * m01
    y0 = (m11 * want_x - m01 * want_y) / det
    y1 = (-m01 * want_x + m00 * want_y) / det
    return j00 * y0 + j10 * y1, j01 * y0 + j11 * y1
