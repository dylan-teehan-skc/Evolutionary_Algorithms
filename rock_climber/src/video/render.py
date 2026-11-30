import math
import os
import random

os.environ["SDL_VIDEODRIVER"] = "dummy"  # headless: must be set before pygame is imported

import imageio_ffmpeg
import pygame
from src.numeric import clamp

# flat cartoon climbing-gym look: plain grey wall, sparse bolt dots, ropes, big smooth coloured holds.
# Hold colours checked with the dataviz validator: every one >= 3:1 contrast against WALL.
WALL, DOT, SEAM, ROPE = (230, 231, 234), (160, 162, 168), (190, 192, 198), (90, 92, 100)
HOLD_COLOURS = [(0x1b, 0x64, 0xbe), (0xd4, 0x50, 0x1a), (0x00, 0x87, 0x6b), (0xb0, 0x78, 0x00),
                (0xc2, 0x30, 0x6f), (0x0a, 0x7a, 0x1e), (0x5a, 0x3c, 0xc8)]
MAT, MAT_SEAM = (60, 90, 150), (45, 70, 120)
INK, HALO, JOINT = (0x1c, 0x24, 0x33), (255, 255, 255), (0xe0, 0x2a, 0x2a)  # navy stickman, white halo, red joints
HELD, FREE = (0x39, 0xd3, 0x53), (255, 255, 255)
BUTTON, BUTTON_RIM = (0xe0, 0x1e, 0x1e), (0x7a, 0x0e, 0x0e)
DOT_PITCH = 0.25  # m
SEAM_PITCH = 1.22  # m, 4 ft sheets
ROPES = (-2.25, -0.75, 0.75, 2.25)  # m, top-rope lines hanging down the wall


class Camera:
    def __init__(self, v, focus_y):
        self.w, self.h, self.s = v["width"], v["height"], v["pixels_per_m"]
        span = self.h / self.s
        self.bottom = max(-0.3, focus_y - 0.45 * span)  # floor stays in view near the start

    def px(self, p):
        return int(self.w / 2 + p[0] * self.s), int(self.h - (p[1] - self.bottom) * self.s)

    def m(self, d):
        return max(1, int(d * self.s))


def _shade(c, f):
    return tuple(clamp(int(v * f), 0, 255) for v in c)


def _blob(rng, cx, cy, r):
    # smooth bean / teardrop: a circle stretched and pinched by two low harmonics
    a2, p2, a3, p3 = rng.uniform(0.1, 0.3), rng.uniform(0, 6.3), rng.uniform(0.05, 0.15), rng.uniform(0, 6.3)
    stretch = rng.uniform(1.0, 1.4)
    pts = []
    for k in range(32):
        t = 2 * math.pi * k / 32
        f = 1 + a2 * math.cos(2 * t + p2) + a3 * math.cos(3 * t + p3)
        pts.append((cx + r * f * stretch * math.cos(t), cy + r * f * math.sin(t)))
    return pts


def _button(s, cam, h):
    # the FINISH button: red push button on a dark plate, labelled
    c, r = cam.px((h["x"], h["y"])), cam.m(h["r"])
    plate = pygame.Rect(0, 0, int(r * 3.4), int(r * 3.4))
    plate.center = c
    pygame.draw.rect(s, (40, 40, 46), plate.move(3, 4), border_radius=6)
    pygame.draw.rect(s, (60, 62, 70), plate, border_radius=6)
    pygame.draw.circle(s, BUTTON_RIM, c, r + 3)
    pygame.draw.circle(s, BUTTON, c, r)
    text = pygame.font.Font(None, max(18, r)).render("FINISH", True, HALO, (40, 40, 46))
    s.blit(text, text.get_rect(midbottom=(c[0], plate.top - 4)))


class Wall:
    # static drawing of the wall and route, rebuilt cheaply every frame from fixed seeds
    def __init__(self, route, v, seed=7):
        self.route, self.v = route, v
        self.top = max(h["y"] for h in route["holds"].values()) + 0.8
        rng = random.Random(seed)
        self.looks = {hid: (rng.choice(HOLD_COLOURS), rng.random()) for hid in sorted(route["holds"])}

    def draw(self, s, cam):
        s.fill(WALL)
        lo, hi = cam.bottom, cam.bottom + cam.h / cam.s
        half = cam.w / cam.s / 2
        for k in range(int(lo / SEAM_PITCH), int(hi / SEAM_PITCH) + 2):
            y = cam.px((0, k * SEAM_PITCH))[1]
            pygame.draw.line(s, SEAM, (0, y), (cam.w, y), 2)
        for i in range(-int(half / DOT_PITCH) - 1, int(half / DOT_PITCH) + 2):
            for j in range(max(1, int(lo / DOT_PITCH)), int(hi / DOT_PITCH) + 2):
                pygame.draw.circle(s, DOT, cam.px((i * DOT_PITCH + (DOT_PITCH / 2 if j % 2 else 0), j * DOT_PITCH)), 2)
        for x in ROPES:
            pygame.draw.line(s, ROPE, cam.px((x, max(0.0, lo))), cam.px((x, hi)), 3)
        for h in self.route["holds"].values():
            if h["kind"] == "button":
                _button(s, cam, h)
                continue
            if h["kind"] == "foot":  # foot-only chip: small and grey, so hand holds and gaps read clearly
                c = cam.px((h["x"], h["y"]))
                pygame.draw.ellipse(s, (95, 98, 108), pygame.Rect(c[0] - cam.m(0.04), c[1] - cam.m(0.02), cam.m(0.08), cam.m(0.04)))
                continue
            colour, shape = self.looks[h["id"]]
            c = cam.px((h["x"], h["y"]))
            pts = _blob(random.Random(shape), c[0], c[1], cam.m(h["r"] * 1.6))
            pygame.draw.polygon(s, _shade(colour, 0.6), [(a + 3, b + 4) for a, b in pts])  # shadow
            pygame.draw.polygon(s, colour, pts)
            pygame.draw.polygon(s, _shade(colour, 0.75), pts, 2)
            pygame.draw.circle(s, (40, 40, 40), (c[0] + 2, c[1] + 1), 2)  # bolt
        floor = cam.px((0, 0))[1]
        if floor < cam.h:
            pygame.draw.rect(s, MAT, pygame.Rect(0, floor, cam.w, cam.h - floor))
            pygame.draw.line(s, MAT_SEAM, (0, floor), (cam.w, floor), 4)


def draw_climber(s, cam, man, obs):
    segs = man.segments()  # torso, then (upper, lower) per limb: right hand, left hand, right foot, left foot
    torso, roots = segs[0], man.roots()
    lines = [(torso[1] if i < 2 else torso[0], r) for i, r in enumerate(roots)] + segs  # bars to shoulders/hips
    centre, r = man.head()
    joints = roots + [segs[1 + 2 * i][1] if i < 2 else segs[1 + 2 * i][0] for i in range(4)]
    for a, b in lines:  # white halo first so the figure separates from the coloured holds
        pygame.draw.line(s, HALO, cam.px(a), cam.px(b), 15)
    for p in joints:
        pygame.draw.circle(s, HALO, cam.px(p), 11)
    pygame.draw.circle(s, HALO, cam.px(centre), cam.m(r) + 4)
    for a, b in lines:
        pygame.draw.line(s, INK, cam.px(a), cam.px(b), 9)
    pygame.draw.circle(s, HALO, cam.px(centre), cam.m(r))
    pygame.draw.circle(s, INK, cam.px(centre), cam.m(r), 6)
    for p in joints:  # shoulders, hips, elbows, knees
        pygame.draw.circle(s, JOINT, cam.px(p), 8)
    for tip, held in zip(obs["tips"], obs["contacts"]):
        pygame.draw.circle(s, INK, cam.px(tip), 11)
        pygame.draw.circle(s, HELD if held is not None else FREE, cam.px(tip), 8)


def frame(wall, man, obs, v, label):
    cam = Camera(v, obs["torso"][1])
    s = pygame.Surface((v["width"], v["height"]))
    wall.draw(s, cam)
    draw_climber(s, cam, man, obs)
    bar = pygame.Surface((v["width"], 34), pygame.SRCALPHA)
    bar.fill((0, 0, 0, 150))
    s.blit(bar, (0, 0))
    s.blit(pygame.font.Font(None, 26).render(label, True, (255, 255, 255)), (12, 9))
    return s


def write_progression(path, config, route, title, clips, replay):
    # shell: one clip per chosen generation; replay(genes, on_frame) runs the episode. Drawing only, no decisions.
    v = config["video"]
    wall = Wall(route, v)
    every = max(1, round(v["playback_speed"] / (v["fps"] * config["body"]["dt"])))
    writer = open_video(path, v)
    for clip in clips:
        last = []

        def on_frame(man, obs, clip=clip, last=last):
            if round(obs["t"] / config["body"]["dt"]) % every:
                return
            label = (f"{title}   generation {clip['gen']}   fitness {clip['best_score']:.2f}   "
                     f"t={obs['t']:.1f}s   x{v['playback_speed']:g}")
            last[:] = [frame(wall, man, obs, v, label)]
            send(writer, last[0])

        episode = replay(clip["best_genome"], on_frame)
        finish = episode and episode.get("finish")
        if finish and finish["time"] is not None:
            caught = len(finish.get("catches", [finish["time"]]))
            status = (("FINISH pressed" if finish.get("top_time") is not None else f"jumps caught {caught}/{finish['jumps']}")
                      if "jumps" in finish else "Top hold verified" if finish.get("top_time") is not None else "Finish grip verified")
            label = pygame.font.Font(None, 26).render(status, True, (255, 255, 255), (32, 48, 38))
            last[0].blit(label, (12, 36))
        for _ in range(v["fps"]):  # hold the last frame for a second between clips
            send(writer, last[0])
    writer.close()


def save_png(path, surface):
    pygame.image.save(surface, str(path))


def open_video(path, v):
    writer = imageio_ffmpeg.write_frames(str(path), (v["width"], v["height"]), fps=v["fps"], codec="libx264",
                                         macro_block_size=2, bitrate=v.get("bitrate"))
    writer.send(None)
    return writer


def send(writer, surface):
    writer.send(pygame.image.tobytes(surface, "RGB"))


pygame.font.init()
