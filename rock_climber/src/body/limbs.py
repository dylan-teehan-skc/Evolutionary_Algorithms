"""The four limbs. Every list of limbs, joints or contacts uses this order: right hand, left hand, right foot, left foot."""
import math
from dataclasses import dataclass

LIMB_NAMES = ("right_hand", "left_hand", "right_foot", "left_foot")
JOINT_NAMES = ("right_shoulder", "right_elbow", "left_shoulder", "left_elbow",
               "right_hip", "right_knee", "left_hip", "left_knee")
HANDS = (0, 1)
FEET = (2, 3)


def is_hand(limb):
    return limb < 2


def is_right(limb):
    return limb % 2 == 0


def partner(limb):
    """The same limb on the other side: right hand <-> left hand, right foot <-> left foot."""
    return limb ^ 1


@dataclass(frozen=True, slots=True)
class LimbSpec:
    name: str
    root_offset: tuple  # shoulder or hip position in torso coordinates
    upper_length: float  # upper arm or thigh
    lower_length: float  # forearm or shin
    rest_angle: float  # direction of a straight limb at zero joint angles: arms up, legs down
    joint_limits: tuple  # ((low, high) of the shoulder or hip, (low, high) of the elbow or knee)
    tip_limits: tuple  # forearm or shin angle relative to the torso
    reach: float  # furthest the tip is ever asked to go from the root


def limb_specs(body):
    """One LimbSpec per limb, built from the `body` section of config.yaml."""
    half_torso = body["torso"]["length"] / 2
    specs = []
    for limb, name in enumerate(LIMB_NAMES):
        side = 1 if is_right(limb) else -1
        arm = is_hand(limb)
        upper = body["upper_arm" if arm else "thigh"]["length"]
        lower = body["forearm" if arm else "shin"]["length"]
        specs.append(LimbSpec(
            name=name,
            root_offset=(side * body["shoulder_half_width" if arm else "hip_half_width"], half_torso if arm else -half_torso),
            upper_length=upper,
            lower_length=lower,
            rest_angle=math.pi / 2 if arm else -math.pi / 2,
            joint_limits=(tuple(body["limits"][JOINT_NAMES[2 * limb]]), tuple(body["limits"][JOINT_NAMES[2 * limb + 1]])),
            tip_limits=tuple(body["limits"][f"{name.split('_')[0]}_{'forearm' if arm else 'shin'}"]),
            reach=body["reach_margin"] * (upper + lower),
        ))
    return specs
