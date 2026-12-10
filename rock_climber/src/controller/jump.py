"""Plan the crouch, upward drive and catch of a jump."""
import math
from dataclasses import replace

from src.body.contacts import hand_point
from src.controller.interface import Move
from src.controller.move_scoring import move_score
from src.body.limbs import limb_root, partner
from src.body.pose_search import nearest_feasible_pose
from src.numeric import limit_to_range

HANG_BELOW_HOLD_M = 0.6
PEAK_RISE_M = 0.45  # only for choosing what to try: physics decides how high the body really gets
DRIVE_RISE_M = 0.6  # past the peak, so the body still carries momentum at the catch
JUMP_COST = 1.0  # score handicap at jump_willingness 0, falling to 0 at willingness 1
FULL_DRIVE_SPEED_M_PER_S = 1.5
LAUNCH_SHIFT_M = 0.2
LAUNCH_SEARCH_HEIGHT_M = 0.4
CROUCH_SEARCH_RADIUS_M = 0.15


def hanging_pose_target(hold):
    return hold.x, hold.y - HANG_BELOW_HOLD_M


def can_launch(hand, supports):
    """True if the other hand and at least one foot stay on to drive the jump."""
    return partner(hand) in supports and any(limb in supports for limb in (2, 3))


def to_hold(world, style, view, hand, hold, anchors, supports):
    if hand not in anchors and hold.id != view.armed_jump:
        return None
    target = hand_point(hold)
    hand_position = anchors.get(hand, view.tips[hand])
    if target[1] <= hand_position[1]:
        return None
    poses = launch_and_peak(world.specs, anchors, view.pose, hand, target)
    if poses is None:
        return None
    launch, peak = poses
    score = move_score(world, style, view, hand, hold.id, peak, supports)
    score -= JUMP_COST * (1 - style.jump_willingness)
    return Move(hand, hold.id, drive_target(launch), score, launch_pose=launch)


def launch_and_peak(specs, held, pose, hand, target):
    """(launch pose, highest torso pose) of a jump bringing `target` within the hand's reach, else None."""
    x, y, angle = pose
    shift = limit_to_range(target[0] - x, -LAUNCH_SHIFT_M, LAUNCH_SHIFT_M)
    launch = nearest_feasible_pose(specs, held, (x + shift, y + LAUNCH_SEARCH_HEIGHT_M, angle), radius=LAUNCH_SEARCH_HEIGHT_M, step=0.05)
    if launch is None:
        return None
    peak = (launch[0], launch[1] + PEAK_RISE_M, launch[2])
    if math.dist(limb_root(peak, specs[hand]), target) <= specs[hand].reach:
        return launch, peak
    return None


def drive_target(launch):
    """Where the leg drive aims the torso."""
    return launch[0], launch[1] + DRIVE_RISE_M, launch[2]


def crouch_pose(specs, held, launch, crouch_m):
    """A pose keeping every hold, `crouch_m` below the launch pose."""
    x, y, angle = launch
    return nearest_feasible_pose(specs, held, (x, y - crouch_m, angle), radius=CROUCH_SEARCH_RADIUS_M, step=0.03) or launch


def final_jump_style(style):
    """The style with the final jump's evolved offsets added to the three jump genes."""
    return replace(
        style,
        jump_crouch_m=limit_to_range(style.jump_crouch_m + style.final_jump_crouch_offset_m, 0.0, 0.15),
        jump_leg_speed=limit_to_range(style.jump_leg_speed + style.final_jump_leg_speed_offset, 0.3, 1.0),
        jump_release_delay_seconds=limit_to_range(
            style.jump_release_delay_seconds + style.final_jump_release_offset_seconds, 0.0, 0.3))
