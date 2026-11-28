# Live progress page for a run: http://localhost:8767 (refreshes every 5 s), with a Stop & save best button.
#   python3 tools/progress_page.py results/V4/logs/dyno_wall_run10_v4.log
# The log is main.py's stdout; the button writes STOP next to it (main.py checks results/V<n>/STOP each generation).
import json
import sys
import re
import time
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import fstat
from pathlib import Path
from shutil import copyfileobj

LOG = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "V4" / "logs" / "dyno_wall_run10_v4.log"
TITLE = f"{escape(LOG.parent.name)} dyno wall · training"
RUN_DETAILS = escape(sys.argv[2]) if len(sys.argv) > 2 else ""
PATTERN = re.compile(r"V\d gen\s+(\d+)\s+best ([\d.]+)\s+evaluations (\d+)")
FLOW_METRICS = re.compile(r"flow [\d.]+  finish ([\d.]+|N/A)  one-hand ([\d.]+)")
# score each stage starts at on dyno_wall: checkpoints verified + jump bonuses (+1 each) + FINISH (+2)
MILESTONES = [(8, "straight climb done"), (10, "jump 1 caught"), (13, "jump 2 caught"),
              (16, "jump 3 caught"), (19, "FINISH pressed")]
W, H, L, R, T, B = 760, 380, 44, 230, 16, 34


def rows(text):
    return [(int(g), float(f), int(e)) for g, f, e in PATTERN.findall(text)]


assert rows("V3 gen   5  best 7.042  evaluations 170") == [(5, 7.042, 170)]
SEEN = []  # (wall time, evaluations) each time the page loads: the recent pace


def eta(done):
    # time left at the pace of the last ~10 minutes (whole run until then); episodes slow as climbers get better
    now = time.time()
    if not SEEN or SEEN[-1][1] != done:
        SEEN.append((now, done))
    started = LOG.stat().st_birthtime if LOG.exists() else now
    recent = [(t, e) for t, e in SEEN if now - t <= 600]
    if len(recent) >= 2 and recent[-1][1] > recent[0][1] and now - recent[0][0] >= 120:
        rate = (recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0])
    elif done > 0:
        rate = done / max(1.0, now - started)
    else:
        return "estimating…", "—"
    h, m = divmod(round((now - started) / 60), 60)
    return f"{h} h {m} min", f"{rate * 60:.0f} evaluations/min"




def chart(data, *, finish=False):
    gens = max(10, data[-1][0] if data else 10)
    if finish:
        low = max(0, 5 * (int(min(t for _, t, _ in data) / 5) - 1))
        top = 5 * (int(max(t for _, t, _ in data) / 5) + 1)
        step = max(5, 5 * round((top - low) / 35))
        ticks = range(low, top + 1, step)
    else:
        low, top, ticks = 0, 20, range(0, 21, 2)
    x = lambda g: L + (W - L - R) * g / gens
    y = lambda f: T + (H - T - B) * (1 - (f - low) / (top - low))
    label = "FINISH time in seconds by generation" if finish else "Best fitness by generation"
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{label}">']
    for v in ticks:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{L - 8}" y="{y(v) + 4:.1f}" class="tick" text-anchor="end">{v}</text>')
    for v, label in (() if finish else MILESTONES):
        reached = data and data[-1][1] >= v
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="mile{" hit" if reached else ""}"/>'
                   f'<text x="{W - R + 8}" y="{y(v) + 4:.1f}" class="mlabel{" hit" if reached else ""}">{"✓ " if reached else ""}{label}</text>')
    for g in range(0, gens + 1, max(1, gens // 5)):
        out.append(f'<text x="{x(g):.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{g}</text>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 2}" class="tick" text-anchor="middle">generation</text>')
    if data:
        pts = " ".join(f"{x(g):.1f},{y(f):.1f}" for g, f, _ in data)
        out.append(f'<polyline points="{pts}" class="line"/>')
        g, f, _ = data[-1]
        out.append(f'<circle cx="{x(g):.1f}" cy="{y(f):.1f}" r="5" class="dot"/>')
        if finish:
            out.append(f'<text x="{W - R + 12}" y="{y(f) + 4:.1f}" class="mlabel hit">{f:.3f} s</text>')
    if not finish:
        out.append(f'<line id="hair" y1="{T}" y2="{H - B}" class="hair" visibility="hidden"/>'
                   f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="transparent" id="hit"/>')
    out.append("</svg>")
    return "".join(out), gens


STOP = LOG.parent / "STOP"  # main.py checks for this file once per generation


class Page(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        # Stop & save: main.py finishes the current generation, then saves the best so far (JSON + video) as usual
        if self.path != "/stop":
            self.send_error(404)
            return
        STOP.touch()
        self.send_response(303)
        self.send_header("Location", "/")
        self.end_headers()

    def do_GET(self):
        if self.path in ("/checkpoint", "/saved-run", "/video"):
            text = LOG.read_text() if LOG.exists() else ""
            match = re.search(r"^run -> (.+)$", text, re.M)
            if self.path == "/checkpoint":
                path = next(LOG.parent.glob("*_best_so_far.json"), None)
            else:
                path = LOG.parent / Path(match[1]).name if match else None
                if path and self.path == "/video":
                    path = path.with_suffix(".mp4") if re.search(r"^\d+ clips -> ", text, re.M) else None
            if path is None or not path.is_file():
                self.send_error(404)
                return
            with path.open("rb") as artifact:
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4" if self.path == "/video" else "application/json")
                self.send_header("Content-Length", str(fstat(artifact.fileno()).st_size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                copyfileobj(artifact, self.wfile)
            return
        if self.path != "/":
            self.send_error(404)
            return
        text = LOG.read_text() if LOG.exists() else ""
        data = rows(text)
        gen, best, done = data[-1] if data else ("—", 0.0, 0)
        metrics = FLOW_METRICS.findall(text)
        finishes = []
        for line in text.splitlines():
            result, time_and_support = PATTERN.search(line), FLOW_METRICS.search(line)
            if result and time_and_support and time_and_support[1] != "N/A":
                finishes.append((int(result[1]), float(time_and_support[1]), int(result[3])))
        flow_stats = ""
        if metrics:
            finish, hanging = metrics[-1]
            finish_label = finish if finish == "N/A" else f"{finish} s"
            flow_stats = f"<p>FINISH <strong>{finish_label}</strong> · Unsupported one-hand time <strong>{hanging} s</strong></p>"
        status = "Training" if data else "Starting"
        stopping = STOP.exists() or "stopped early" in text
        if stopping:
            status = "Stopping · saving the best so far and rendering its video"
        if re.search(r"^run -> ", text, re.M):
            status = "Saved · rendering video"
        if re.search(r"^\d+ clips -> ", text, re.M):
            status = f"Video ready · results/{LOG.parent.name}/"
        if "Traceback (most recent call last):" in text:
            status = f"Run error · check {LOG.name}"
        files = '<a href="/checkpoint" download="best_so_far.json">Best genome checkpoint</a>' if data else ""
        if re.search(r"^run -> ", text, re.M):
            files += ' · <a href="/saved-run" download="saved_run.json">Saved run</a>'
        if re.search(r"^\d+ clips -> ", text, re.M):
            files += ' · <a href="/video" target="_blank" rel="noopener">Watch saved video</a>'
        button = "" if stopping or re.search(r"^run -> ", text, re.M) else (
            '<form method="post" action="/stop" onsubmit="return confirm(\'Stop training after this generation and save the best so far?\')">'
            '<button type="submit">Stop &amp; save best</button></form>')
        svg, gens = chart(data)
        if finishes:
            finish_svg, _ = chart(finishes, finish=True)
            svg = (f"<section><h2>Time to FINISH</h2><p>Simulation seconds · lower is better</p>{finish_svg}</section>"
                   f"<details><summary>Fitness by generation</summary>{svg}</details>")
        left, pace = eta(done)
        table = "".join(f"<tr><td>{g}</td><td>{f:.3f}</td><td>{e:,}</td></tr>" for g, f, e in reversed(data))
        page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="5">
<title>{TITLE}</title>
<style>
:root {{color-scheme:dark;font:16px system-ui;background:#101318;color:#edf2f6}}
body {{margin:0;padding:6vh 5vw}} main {{max-width:50rem;margin:auto}}
h1 {{font-size:clamp(1.8rem,5vw,2.8rem);margin:0 0 .75rem}} p {{color:#b6c4d0;margin:.4rem 0}}
strong {{color:#edf2f6}} progress {{width:100%;height:1.1rem;accent-color:#5bd8bf}}
.row {{display:flex;justify-content:space-between}} svg {{width:100%;height:auto;margin-top:1rem}}
.grid {{stroke:#252b34;stroke-width:1}} .tick {{fill:#8a98a6;font-size:12px}}
.mile {{stroke:#3a4452;stroke-width:1;stroke-dasharray:4 4}} .mile.hit {{stroke:#5bd8bf;opacity:.6}}
.mlabel {{fill:#8a98a6;font-size:12px}} .mlabel.hit {{fill:#edf2f6}}
.line {{fill:none;stroke:#5bd8bf;stroke-width:2;stroke-linejoin:round}} .dot {{fill:#5bd8bf;stroke:#101318;stroke-width:2}}
.hair {{stroke:#8a98a6;stroke-width:1}}
#tip {{position:fixed;pointer-events:none;background:#1c222b;border:1px solid #333c48;border-radius:6px;padding:4px 8px;font-size:13px;display:none}}
button {{margin-top:.75rem;font:inherit;padding:.5rem 1rem;border-radius:8px;border:1px solid #e0605a;background:#2a1517;color:#ffd9d6;cursor:pointer}}
button:hover {{background:#3a1c1f}} button:focus-visible {{outline:2px solid #ffd9d6;outline-offset:2px}}
details {{margin-top:1rem;color:#b6c4d0}} table {{border-collapse:collapse;font-size:13px}} td {{padding:2px 12px 2px 0}}
</style>
<main><h1>{TITLE}</h1>
<p>{escape(status)}{f" · {RUN_DETAILS}" if RUN_DETAILS else ""}</p>
<p class="row"><span><strong>{done:,}</strong> evaluations · runs until you press Stop &amp; save</span><span>{pace}</span></p>
<p>Running for <strong>{left}</strong></p>
<p>Generation <strong>{gen}</strong> · Best fitness <strong>{best:.3f}</strong></p>
{flow_stats}
{button}
<p>{files}</p>
{svg}
<p>Score = checkpoints verified (14 on this wall) + 1 per jump caught + 2 for FINISH, plus under 1 point of partial credit.
Dashed lines mark where each stage starts.</p>
<details><summary>Table: best fitness per generation</summary><table><tr><td>gen</td><td>best</td><td>evaluations</td></tr>{table}</table></details>
<div id="tip"></div>
<script>
const data = {json.dumps([[g, f] for g, f, _ in data])}, gens = {gens};
const hit = document.getElementById("hit"), svg = hit.ownerSVGElement, hair = document.getElementById("hair"), tip = document.getElementById("tip");
hit.addEventListener("mousemove", e => {{
  const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
  const q = p.matrixTransform(svg.getScreenCTM().inverse());
  const g = Math.round((q.x - {L}) / ({W - L - R}) * gens);
  const row = data.filter(d => d[0] <= g).pop(); if (!row) return;
  const gx = {L} + ({W - L - R}) * row[0] / gens;
  hair.setAttribute("x1", gx); hair.setAttribute("x2", gx); hair.setAttribute("visibility", "visible");
  tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY - 28 + "px";
  tip.textContent = "generation " + row[0] + " · best " + row[1].toFixed(3);
}});
hit.addEventListener("mouseleave", () => {{ tip.style.display = "none"; hair.setAttribute("visibility", "hidden"); }});
</script></main></html>""".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)


with ThreadingHTTPServer(("0.0.0.0", 8767), Page) as server:  # home Wi-Fi: phone at http://<laptop IP>:8767
    print("http://localhost:8767", flush=True)
    server.serve_forever()
