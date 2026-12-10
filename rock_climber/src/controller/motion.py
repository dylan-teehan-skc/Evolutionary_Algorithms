"""From controller state to motor commands: the torso setpoint's glide, where a free limb aims, and every joint's rate.

Supporting limbs move the torso as one rigid body toward the setpoint; free limbs servo toward their joint targets.
"""
import math

from src.body.limbs import is_hand, limb_root, solve_joint_angles_toward
from src.controller.motors import hold_rates, servo, twist_toward
from src.controller.move_scoring import limb_target

BASE_SPEED_M_PER_S = 0.5
TURN_SPEED_RAD_PER_S = 1.0
TORSO_GAIN_PER_S = 4.0
FOOT_HOVER_M = 0.06
FOOT_PRESS_M = 0.015  # aiming just below the ledge's rest point makes the foot load it
FOOT_OVER_LEDGE_M = 0.03
FLAG_OUT_M, FLAG_DROP_M = 0.45, 0.5
FEET = (2, 3)


# ---- the torso setpoint ----

def torso_speed(state, style):
    return state.glide_speed or BASE_SPEED_M_PER_S * style.torso_speed_scale


def _turn_speed(style):
    return TURN_SPEED_RAD_PER_S * style.torso_speed_scale


def glide_seconds(state, style):
    """Time the torso setpoint takes from glide_from to glide_to."""
    start_pose, end_pose = state.glide_from, state.glide_to
    return max(math.dist(start_pose[:2], end_pose[:2]) / torso_speed(state, style),
               abs(end_pose[2] - start_pose[2]) / _turn_speed(style))


def setpoint(state, t, style):
    """(torso setpoint pose at time t, whether it has arrived)."""
    fraction = min(1.0, (t - state.phase_start) / max(glide_seconds(state, style), 1e-9))
    pose = tuple(start + fraction * (end - start) for start, end in zip(state.glide_from, state.glide_to))
    return pose, fraction >= 1.0


# ---- joint rates ----

def joint_rates(style, world, state, observation, setpoint_pose, moving, aim_frame):
    """(joint targets, joint rates). `moving` is the limb travelling to state.move.hold (or None); it aims from the
    torso pose `aim_frame`."""
    targets = list(state.joint_targets)
    if moving is not None:
        _aim_moving_limb(style, world, observation, targets, moving, state.move.hold, aim_frame, setpoint_pose)
    twist = twist_toward(observation.torso, setpoint_pose, TORSO_GAIN_PER_S, torso_speed(state, style),
                         _turn_speed(style))
    rates, support_joints = [0.0] * 8, []
    for limb, spec in enumerate(world["specs"]):
        joints = _joints(limb)
        if observation.placed[limb] is not None and limb != moving:
            angles = observation.joint_angles[joints]
            rates[joints] = hold_rates(observation.torso, twist, spec, angles, observation.anchors[limb])
            targets[joints] = angles  # a support has no target of its own: it holds whatever angle it is at
            support_joints += [2 * limb, 2 * limb + 1]
        else:
            rates[joints] = _servo_rates(style, world, observation, targets, limb)
    _share_rate_limit(rates, support_joints, world["max_rate"])
    return targets, rates


def _joints(limb):
    """The slice of a joint list holding this limb's two joints."""
    return slice(2 * limb, 2 * limb + 2)


def _limb_angles(observation, limb):
    return observation.joint_angles[2 * limb], observation.joint_angles[2 * limb + 1]


def _set_targets(targets, limb, angles):
    """Store solved joint angles for the limb; an unsolvable target (None) keeps the old ones."""
    if angles is not None:
        targets[_joints(limb)] = angles


def _servo_rates(style, world, observation, targets, limb):
    stiffness, smoothing = ((style.arm_stiffness, style.arm_smoothing) if is_hand(limb)
                            else (style.leg_stiffness, style.leg_smoothing))
    return [servo(targets[joint], observation.joint_angles[joint], observation.joint_speeds[joint], stiffness,
                  smoothing, world["max_rate"])
            for joint in range(2 * limb, 2 * limb + 2)]


def _share_rate_limit(rates, support_joints, max_rate):
    """Scale all support rates together if any is too fast: clipping one joint alone would make them fight."""
    fastest = max([abs(rates[joint]) for joint in support_joints] + [0.0])
    if fastest > max_rate:
        for joint in support_joints:
            rates[joint] *= max_rate / fastest


# ---- free limb targets ----

def _aim_moving_limb(style, world, observation, targets, limb, hold_id, aim_frame, setpoint_pose):
    aim = _aim(world, observation, limb, hold_id)
    _set_targets(targets, limb, solve_joint_angles_toward(aim_frame, world["specs"][limb], aim,
                                                          _limb_angles(observation, limb)))
    if is_hand(limb):
        _counterbalance(style, world, observation, setpoint_pose, world["route"].holds[hold_id], targets)


def _aim(world, observation, limb, hold_id):
    """The point the moving limb's tip is driven toward."""
    target = limb_target(world, limb, hold_id)
    return target if is_hand(limb) else _foot_aim(observation.tips[limb], target)


def _foot_aim(tip, target):
    """Below the ledge: come up beside it to a point above. Above it: step straight down onto it."""
    level_with_ledge = tip[1] >= target[1] - FOOT_PRESS_M
    hovering_over_ledge = abs(tip[0] - target[0]) <= FOOT_OVER_LEDGE_M and tip[1] >= target[1] - FOOT_HOVER_M
    if level_with_ledge or hovering_over_ledge:
        return target[0], target[1] - FOOT_PRESS_M
    return target[0], target[1] + FOOT_HOVER_M


def _counterbalance(style, world, observation, setpoint_pose, hold, targets):
    """During a hand reach, each free leg swings out on the side away from the reach."""
    if style.free_leg_counterbalance <= 0:
        return
    away = -1 if hold.x >= setpoint_pose[0] else 1
    for foot in FEET:
        if observation.placed[foot] is None:
            _set_targets(targets, foot, _swing_out_angles(style, world, observation, setpoint_pose, foot, away))


def _swing_out_angles(style, world, observation, setpoint_pose, foot, away):
    spec = world["specs"][foot]
    hip_x, hip_y = limb_root(setpoint_pose, spec)
    target = (hip_x + away * FLAG_OUT_M * style.free_leg_counterbalance, hip_y - FLAG_DROP_M)
    return solve_joint_angles_toward(setpoint_pose, spec, target, _limb_angles(observation, foot))
