# Render one saved climber's full climb on a wall as an MP4, and print what it did.
#   cd rock_ga && ../.venv/bin/python tools/render_climber.py results/V6/V6_dyno_wall_finish_19_516.json results/V6/out.mp4
#   optional 3rd arg: a route file (default routes/dyno_wall.json)
# The genome length picks the controller version for a run or best-so-far checkpoint.
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scoring.fitness import score  # noqa: E402
from src.walls.routes import load  # noqa: E402
from src.sim.episode import run_episode  # noqa: E402
from src.video.render import write_progression  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    saved, out = Path(sys.argv[1]), Path(sys.argv[2])
    route = load(Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "routes" / "dyno_wall.json")
    config = yaml.safe_load((HERE / "config.yaml").read_text())
    clip = json.loads(saved.read_text())
    clip.setdefault("gen", 0)
    run = run_episode(config, route, clip["best_genome"])
    write_progression(out, config, route, saved.stem, [clip], lambda g, on_frame: run_episode(config, route, g, on_frame=on_frame))
    f = run["finish"] or {}
    print(out, "| score", round(score(run, route["checkpoints"], config["fitness"]), 3), "| jumps held at",
          [round(t, 1) for t in f.get("catches", [])], "|", run["end"], "at", round(run["trace"][-1]["t"], 1), "s")
