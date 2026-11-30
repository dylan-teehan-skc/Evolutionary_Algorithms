"""What the controller sees each tick, what it asks the body to do, and where the climber is in the jump sequence.

Limb lists always use the order right hand, left hand, right foot, left foot; joint lists hold two angles per limb.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Observation:
    t: float
    torso: tuple
    torso_velocity: tuple
    joint_angles: list
    joint_speeds: list
    tips: list
    contacts: list  # holds bearing weight now; unlike `placed`, a foot counts only while its ledge pushes it
    placed: list
    anchors: list
    loads: list


@dataclass(frozen=True, slots=True)
class Command:
    joint_rates: list
    release: list = field(default_factory=list)
    grip: list = field(default_factory=list)
    place_foot: list = field(default_factory=list)
    slack: list = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class JumpProgress:
    """Set by the episode, read by the controller."""
    armed_jump: str | None = None
    goal_after_catch: tuple | None = None

    @property
    def has_caught(self):
        return self.goal_after_catch is not None
