"""Joint rate commands: a servo for free limbs, and resolved rates that keep supporting limbs on their holds."""
import math

from src.body.limbs import limb_points, limb_root
from src.numeric import clamp

DAMPING_M2 = 0.02  # damped least squares, used only near a straight limb
SINGULAR_M2 = 0.02  # |det J| below which damping fades in
PULL_BACK_PER_S = 5.0
PULL_BACK_MAX_M_PER_S = 0.05  # a drifted contact is nudged back, never crushed


def servo(target, angle, speed, stiffness, smoothing, max_rate):
    """Velocity command toward a joint target, capped at the motor's rate.

    The motors are velocity sources, so `speed` is last tick's command and the textbook PD form oscillates for
    smoothing >= 1; blending in the current speed instead is stable for any smoothing >= 0."""
    return clamp((stiffness * (target - angle) + smoothing * speed) / (1 + smoothing), -max_rate, max_rate)


def twist_toward(pose, setpoint, gain, max_speed, max_turn):
    """Torso velocity (vx, vy, w) driving the pose to the setpoint, capped in speed and turn rate."""
    dx, dy = setpoint[0] - pose[0], setpoint[1] - pose[1]
    speed = gain * math.hypot(dx, dy)
    scale = min(speed, max_speed) / speed if speed > 0 else 0.0
    turn = clamp(gain * (setpoint[2] - pose[2]), -max_turn, max_turn)
    return gain * dx * scale, gain * dy * scale, turn


def hold_rates(pose, twist, spec, angles, anchor):
    """Joint rates keeping a supporting limb's tip on its anchor while the torso moves with `twist`.

    Every support solved this way describes one rigid torso motion, so the motors never fight."""
    vx, vy, w = twist
    root_x, root_y = limb_root(pose, spec)
    root_velocity = (vx - w * (root_y - pose[1]), vy + w * (root_x - pose[0]))
    _, tip = limb_points(pose, spec, *angles)
    error_x, error_y = anchor[0] - tip[0], anchor[1] - tip[1]
    error = math.hypot(error_x, error_y)
    pull = min(PULL_BACK_PER_S, PULL_BACK_MAX_M_PER_S / error) if error > 0 else 0.0
    want = (pull * error_x - root_velocity[0], pull * error_y - root_velocity[1])
    a1 = spec.rest_angle + pose[2] + angles[0]
    a2 = a1 + angles[1]
    # columns: tip velocity per unit absolute rate of each segment
    j = ((-spec.upper_length * math.sin(a1), -spec.lower_length * math.sin(a2)),
         (spec.upper_length * math.cos(a1), spec.lower_length * math.cos(a2)))
    # damped least squares: rates = J^T (J J^T + D I)^-1 want
    det_j = abs(j[0][0] * j[1][1] - j[0][1] * j[1][0])
    d = DAMPING_M2 * max(0.0, 1 - det_j / SINGULAR_M2) ** 2
    m00 = j[0][0] ** 2 + j[0][1] ** 2 + d
    m01 = j[0][0] * j[1][0] + j[0][1] * j[1][1]
    m11 = j[1][0] ** 2 + j[1][1] ** 2 + d
    det = m00 * m11 - m01 * m01
    y0 = (m11 * want[0] - m01 * want[1]) / det
    y1 = (-m01 * want[0] + m00 * want[1]) / det
    upper_rate = j[0][0] * y0 + j[1][0] * y1  # absolute rates of the two segments
    lower_rate = j[0][1] * y0 + j[1][1] * y1
    return upper_rate - w, lower_rate - upper_rate
