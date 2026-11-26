# writes PNG stills of the wall and the climber's start stance: look before running anything
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.walls.routes import load  # noqa: E402
from src.sim.climber import Climber  # noqa: E402
from src.video.render import Wall, frame, save_png  # noqa: E402

if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((here / "config.yaml").read_text())
    out = here / "results" / "previews"
    out.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:] or sorted((here / "routes").glob("*.json")):
        route = load(Path(path))
        man = Climber(config, route)
        obs = man.observe()
        wall = Wall(route, config["video"])
        save_png(out / f"preview_{route['name']}_start.png", frame(wall, man, obs, config["video"], f"{route['name']}  start stance"))
        overview = dict(config["video"], pixels_per_m=config["video"]["height"] / (wall.top + 0.4))
        obs_low = dict(obs, torso=(0, -99, 0))  # camera pinned to the floor: whole wall in view
        save_png(out / f"preview_{route['name']}_wall.png", frame(wall, man, obs_low, overview, f"{route['name']}  whole wall"))
        print("wrote", out / f"preview_{route['name']}_start.png", out / f"preview_{route['name']}_wall.png")
