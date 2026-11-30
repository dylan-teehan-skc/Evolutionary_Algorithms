import math

from src.body.kinematics import limb_points, limb_root
from src.numeric import clamp

DAMPING = 0.02  # m^2, damped least squares applied only near a straight limb
SINGULAR = 0.02  # m^2, |det J| below which damping fades in
PULL_BACK = 5.0  # 1/s, how fast a supporting tip that has drifted is pulled back to its contact point
PULL_MAX = 0.05  # m/s, cap on that pull-back so a drifted contact is nudged, never crushed


def servo(target, angle, speed, kp, kd, max_rate):
    # velocity command toward a joint target, capped at the motor's rate. The motors are velocity sources, so
    # `speed` is last tick's command; the textbook kp*e - kd*speed then oscillates for kd >= 1. Here kd blends
    # in the current speed instead (command smoothing), the velocity-motor form of damping: stable for kd >= 0.
    return clamp((kp * (target - angle) + kd * speed) / (1 + kd), -max_rate, max_rate)


def twist_toward(pose, sp, gain, max_speed, max_turn):
    # torso velocity (vx, vy, w) driving the pose to the setpoint, capped in speed and turn rate
    dx, dy = sp[0] - pose[0], sp[1] - pose[1]
    v = gain * math.hypot(dx, dy)
    k = min(v, max_speed) / v if v > 0 else 0.0
    w = clamp(gain * (sp[2] - pose[2]), -max_turn, max_turn)
    return gain * dx * k, gain * dy * k, w


def hold_rates(pose, twist, spec, q, anchor):
    # joint rates (q1', q2') keeping a supporting limb's tip on its contact point while the torso moves with
    # `twist`. Every support solved this way describes one rigid torso motion, so the motors never fight.
    vx, vy, w = twist
    rx, ry = limb_root(pose, spec)
    root_v = (vx - w * (ry - pose[1]), vy + w * (rx - pose[0]))
    _, tip = limb_points(pose, spec, *q)
    ex, ey = anchor[0] - tip[0], anchor[1] - tip[1]
    e = math.hypot(ex, ey)
    k = min(PULL_BACK, PULL_MAX / e) if e > 0 else 0.0
    want = (k * ex - root_v[0], k * ey - root_v[1])
    a1 = spec.rest_angle + pose[2] + q[0]
    a2 = a1 + q[1]
    # columns: tip velocity per unit absolute rate of each segment
    j = ((-spec.upper_length * math.sin(a1), -spec.lower_length * math.sin(a2)),
         (spec.upper_length * math.cos(a1), spec.lower_length * math.cos(a2)))
    # damped least squares: rates = J^T (J J^T + D I)^-1 want, with D zero unless the limb is nearly straight
    det_j = abs(j[0][0] * j[1][1] - j[0][1] * j[1][0])
    d = DAMPING * max(0.0, 1 - det_j / SINGULAR) ** 2
    m00 = j[0][0] ** 2 + j[0][1] ** 2 + d
    m01 = j[0][0] * j[1][0] + j[0][1] * j[1][1]
    m11 = j[1][0] ** 2 + j[1][1] ** 2 + d
    det = m00 * m11 - m01 * m01
    y0 = (m11 * want[0] - m01 * want[1]) / det
    y1 = (-m01 * want[0] + m00 * want[1]) / det
    s1 = j[0][0] * y0 + j[1][0] * y1  # absolute rate of segment 1
    s2 = j[0][1] * y0 + j[1][1] * y1
    return s1 - w, s2 - s1
