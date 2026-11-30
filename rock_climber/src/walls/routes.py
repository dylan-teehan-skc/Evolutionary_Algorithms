"""The wall: its holds, the four start holds, the checkpoints, and the jumps in order.

routes/dyno_wall.json stores holds as compact [id, x, y, radius, kind] rows; `load` turns them into Hold objects.
"""
import json
from dataclasses import dataclass

HAND_CAPACITY_N = {"jug": 400.0, "crimp": 250.0, "sloper": 200.0, "pinch": 300.0, "foot": 150.0, "button": 400.0}


@dataclass(frozen=True, slots=True)
class Hold:
    id: str
    x: float
    y: float
    radius: float
    kind: str  # jug, crimp, sloper, pinch, foot (feet only) or button (the FINISH plate, hands only)
    capacity: float  # newtons a hand pin on this hold can take


@dataclass(frozen=True, slots=True)
class Route:
    name: str
    seconds: float
    holds: dict
    start: list  # right hand, left hand, right foot, left foot
    checkpoints: list  # (x, y, radius) torso targets in climbing order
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
