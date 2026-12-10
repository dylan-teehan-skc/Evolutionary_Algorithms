"""Per-tick data. Limb order is right hand, left hand, right foot, left foot, with two joints each."""
from dataclasses import dataclass, field, replace
from enum import Enum

from src.body.limbs import is_hand
from src.walls.routes import Route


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


@dataclass(slots=True)
class Command:
    joint_rates: list = field(default_factory=list)
    release: list = field(default_factory=list)
    grip: list = field(default_factory=list)
    place_foot: list = field(default_factory=list)
    slack: list = field(default_factory=list)

    def aim_foot(self, limb, hold):
        if not is_hand(limb):
            self.place_foot.append((limb, hold))


@dataclass(frozen=True, slots=True)
class JumpProgress:
    """Set by the episode, read by the controller."""
    armed_jump: str | None = None
    goal_after_catch: tuple | None = None

    @property
    def has_caught(self):
        return self.goal_after_catch is not None


class Phase(Enum):
    STABILISE = "stabilise"
    REPOSITION = "reposition"
    PREPARE = "prepare"
    REACH = "reach"
    CROUCH = "crouch"
    DRIVE = "drive"


@dataclass(frozen=True, slots=True)
class World:
    route: Route
    specs: list
    foot_radius_m: float
    weight: float
    leg_length: float
    max_rate: float


@dataclass(frozen=True, slots=True)
class Move:
    limb: int | None  # None: move only the torso
    hold: str | None
    pose: tuple
    score: float
    launch_pose: tuple | None = None
    from_hold: str | None = None
    origin: tuple | None = None
    recovering: bool = False

    @property
    def is_jump(self):
        return self.launch_pose is not None


@dataclass(frozen=True, slots=True)
class ControllerState:
    phase: Phase
    phase_start: float
    glide_from: tuple
    glide_to: tuple
    joint_targets: tuple
    blocked: dict
    visits: dict
    move_log: list
    move: Move | None = None
    checkpoint: int = 0
    glide_speed: float | None = None
    released_at: float | None = None
    settled_at: float | None = None

    def enter(self, phase, observation, target, *, glide_speed=None, **changes):
        return replace(self, phase=phase, phase_start=observation.t, glide_from=observation.torso,
                       glide_to=target, glide_speed=glide_speed, released_at=None, settled_at=None, **changes)
