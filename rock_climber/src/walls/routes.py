"""The wall: its holds, the four start holds, the checkpoints, and the jumps in order.

routes/dyno_wall.json stores holds as compact [id, x, y, radius, kind] rows; `load` turns them into Hold objects.
"""
import json
from dataclasses import dataclass

# Old 8 kg values x 70/8.
HAND_CAPACITY_N = {"jug": 3500.0, "crimp": 2187.5, "sloper": 1750.0, "pinch": 2625.0, "foot": 1312.5, "button": 3500.0}


@dataclass(frozen=True, slots=True)
class Hold:
    id: str
    x: float
    y: float
    radius: float
    kind: str
    capacity: float

    @property
    def is_foot_only(self):
        """True for a foot chip, which hands cannot grip."""
        return self.kind == "foot"


@dataclass(frozen=True, slots=True)
class Route:
    name: str
    seconds: float
    holds: dict
    start: list
    checkpoints: list
    top: str | None
    finish_requires_jump: bool
    jump_holds: list
    checkpoints_before_jump: list | None


def from_dict(data):
    """Build a Route from the JSON form used in routes/*.json."""
    holds = {hold_id: Hold(hold_id, float(x), float(y), float(radius), kind, HAND_CAPACITY_N[kind])
             for hold_id, x, y, radius, kind in data["holds"]}
    return Route(
        name=data["name"], seconds=float(data["seconds"]), holds=holds, start=list(data["start"]),
        checkpoints=[tuple(map(float, checkpoint)) for checkpoint in data["checkpoints"]],
        top=data.get("top"), finish_requires_jump=data.get("finish_requires_dyno", False), jump_holds=list(data["dynos"]),
        checkpoints_before_jump=data.get("jump_gates"))


def load(path):
    """Read a route from its JSON file."""
    return from_dict(json.loads(path.read_text()))
