"""Turn a torso destination and a limb target into eight joint speeds."""
import math

from src.body.limbs import is_hand, limb_root, solve_joint_angles_toward
from src.controller.interface import Phase
from src.controller.motors import hold_rates, servo, twist_toward
from src.controller.planner import limb_target

BASE_SPEED_M_PER_S = 0.5
TURN_SPEED_RAD_PER_S = 1.0
FOOT_HOVER_M = 0.06
FOOT_PRESS_M = 0.015  # aiming just below the ledge's rest point makes the foot load it
FOOT_OVER_LEDGE_M = 0.03
TORSO_GAIN_PER_S = 4.0
FLAG_OUT_M, FLAG_DROP_M = 0.45, 0.5


def _torso_speed(state, style):
    return state.glide_speed or BASE_SPEED_M_PER_S * style.torso_speed_scale


def glide_seconds(state, style):
    """Time the torso setpoint takes from glide_from to glide_to."""
    start_pose, end_pose = state.glide_from, state.glide_to
    return max(math.dist(start_pose[:2], end_pose[:2]) / _torso_speed(state, style),
               abs(end_pose[2] - start_pose[2]) / (TURN_SPEED_RAD_PER_S * style.torso_speed_scale))


def setpoint(state, t, style):
    """Interpolate the torso pose between the start and end of this phase."""
    fraction = min(1.0, (t - state.phase_start) / max(glide_seconds(state, style), 1e-9))
    return tuple(x + fraction * (y - x) for x, y in zip(state.glide_from, state.glide_to))


def _moving_limb(state):
    if state.phase is Phase.REACH or (state.phase is Phase.DRIVE and state.released_at is not None):
        return state.move.limb
    return None


def _aim(world, state, observation, limb):
    target = limb_target(world, limb, state.move.hold)
    if is_hand(limb):
        return target
    tip = observation.tips[limb]
    # below the ledge: come up beside it to a point above; above it: step straight down onto it
    above = tip[1] >= target[1] - FOOT_PRESS_M or (abs(tip[0] - target[0]) <= FOOT_OVER_LEDGE_M
                                                   and tip[1] >= target[1] - FOOT_HOVER_M)
    return (target[0], target[1] - FOOT_PRESS_M) if above else (target[0], target[1] + FOOT_HOVER_M)


def _free_limb_targets(style, world, state, observation, setpoint_pose):
    targets = list(state.joint_targets)
    moving = _moving_limb(state)
    if moving is None:
        return targets, moving

    def aim(limb, pose, target):
        joints = slice(2 * limb, 2 * limb + 2)
        solved = solve_joint_angles_toward(pose, world.specs[limb], target, observation.joint_angles[joints])
        if solved is not None:
            targets[joints] = solved

    # A jumping hand reaches from the actual torso while its setpoint races ahead.
    pose = observation.torso if state.phase is Phase.DRIVE else setpoint_pose
    aim(moving, pose, _aim(world, state, observation, moving))
    if is_hand(moving) and style.free_leg_counterbalance > 0:
        hold = world.route.holds[state.move.hold]
        away = -1 if hold.x >= setpoint_pose[0] else 1
        for foot in (2, 3):
            if observation.placed[foot] is None:
                x, y = limb_root(setpoint_pose, world.specs[foot])
                aim(foot, setpoint_pose, (x + away * FLAG_OUT_M * style.free_leg_counterbalance, y - FLAG_DROP_M))
    return targets, moving


def joint_rates(style, world, state, observation):
    """Supports: rates for one rigid torso motion toward the setpoint. Free limbs: servo toward their targets."""
    setpoint_pose = setpoint(state, observation.t, style)
    targets, moving = _free_limb_targets(style, world, state, observation, setpoint_pose)
    twist = twist_toward(observation.torso, setpoint_pose, TORSO_GAIN_PER_S, _torso_speed(state, style),
                         TURN_SPEED_RAD_PER_S * style.torso_speed_scale)
    rates, support_joints = [0.0] * 8, []
    for limb, spec in enumerate(world.specs):
        joints = slice(2 * limb, 2 * limb + 2)
        angles, speeds = observation.joint_angles[joints], observation.joint_speeds[joints]
        if observation.placed[limb] is not None and limb != moving:
            rates[joints] = hold_rates(observation.torso, twist, spec, angles, observation.anchors[limb])
            targets[joints] = angles
            support_joints += [2 * limb, 2 * limb + 1]
        else:
            stiffness, smoothing = ((style.arm_stiffness, style.arm_smoothing) if is_hand(limb)
                                    else (style.leg_stiffness, style.leg_smoothing))
            rates[joints] = [servo(target, angle, speed, stiffness, smoothing, world.max_rate)
                             for target, angle, speed in zip(targets[joints], angles, speeds)]
    fastest = max((abs(rates[joint]) for joint in support_joints), default=0.0)
    if fastest > world.max_rate:  # scale supports together: clipping one joint alone would make them fight
        for joint in support_joints:
            rates[joint] *= world.max_rate / fastest
    return targets, rates
