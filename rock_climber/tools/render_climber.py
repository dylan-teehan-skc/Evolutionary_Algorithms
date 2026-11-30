"""Render one saved climber's full climb on the dyno wall as an MP4, and print what it did.

    uv run python tools/render_climber.py results/climbers/final_climber.json [out.mp4]
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scoring.fitness import score  # noqa: E402
from src.sim.episode import run_episode  # noqa: E402
from src.video.render import write_progression  # noqa: E402
from src.walls.routes import load  # noqa: E402

if __name__ == "__main__":
    saved = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"{saved.stem}.mp4")
    route = load(ROOT / "routes" / "dyno_wall.json")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    clip = json.loads(saved.read_text())
    # a training run's record has no generation; label it 0
    clip.setdefault("gen", 0)
    replay = lambda genome, on_frame=None: run_episode(config, route, genome, on_frame=on_frame)
    write_progression(out, config, route, saved.stem, [clip], replay)
    run = replay(clip["best_genome"])
    print(out, "| score", round(score(run, route.checkpoints, config["fitness"]), 3), "| jumps caught at",
          [round(t, 1) for t in run["finish"]["catches"]], "|", run["end"], "at", round(run["trace"][-1]["t"], 1), "s")
