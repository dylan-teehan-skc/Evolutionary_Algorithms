"""Draws the wall and the stickman with pygame and writes the progression video with ffmpeg.

Drawing only: every decision comes from the episode being replayed.
"""
import math
import os
import random

# headless: must be set before pygame is imported
os.environ["SDL_VIDEODRIVER"] = "dummy"

import imageio_ffmpeg
import pygame
from src.numeric import clamp

pygame.font.init()

# every hold colour has at least 3:1 contrast against WALL
WALL, DOT, SEAM, ROPE = (230, 231, 234), (160, 162, 168), (190, 192, 198), (90, 92, 100)
HOLD_COLOURS = [(0x1b, 0x64, 0xbe), (0xd4, 0x50, 0x1a), (0x00, 0x87, 0x6b), (0xb0, 0x78, 0x00),
                (0xc2, 0x30, 0x6f), (0x0a, 0x7a, 0x1e), (0x5a, 0x3c, 0xc8)]
FOOT_CHIP, BOLT = (95, 98, 108), (40, 40, 40)
MAT, MAT_SEAM = (60, 90, 150), (45, 70, 120)
INK, HALO, JOINT = (0x1c, 0x24, 0x33), (255, 255, 255), (0xe0, 0x2a, 0x2a)
HELD, FREE = (0x39, 0xd3, 0x53), (255, 255, 255)
BUTTON, BUTTON_RIM = (0xe0, 0x1e, 0x1e), (0x7a, 0x0e, 0x0e)
BUTTON_PLATE, BUTTON_PLATE_SHADOW = (60, 62, 70), (40, 40, 46)
LABEL_TEXT, STATUS_BACKGROUND = (255, 255, 255), (32, 48, 38)
DOT_PITCH_M = 0.25
SEAM_PITCH_M = 1.22
ROPES_X_M = (-2.25, -0.75, 0.75, 2.25)
HOLD_LOOK_SEED = 7
LOWEST_VIEW_M = -0.3


class Camera:
    """Maps metres on the wall to pixels, following the climber's height."""

    def __init__(self, video, focus_y):
        self.width, self.height, self.pixels_per_m = video["width"], video["height"], video["pixels_per_m"]
        self.bottom = max(LOWEST_VIEW_M, focus_y - 0.45 * (self.height / self.pixels_per_m))

    def point(self, point):
        """Pixel position of a wall point in metres."""
        x, y = point
        return int(self.width / 2 + x * self.pixels_per_m), int(self.height - (y - self.bottom) * self.pixels_per_m)

    def length(self, metres):
        """Pixel length of a distance in metres, at least 1."""
        return max(1, int(metres * self.pixels_per_m))


def _shade(colour, factor):
    return tuple(clamp(int(channel * factor), 0, 255) for channel in colour)


def _blob(random_numbers, centre_x, centre_y, radius):
    # smooth bean / teardrop: a circle stretched and pinched by two low harmonics
    a2, p2, a3, p3 = (random_numbers.uniform(0.1, 0.3), random_numbers.uniform(0, 6.3),
                      random_numbers.uniform(0.05, 0.15), random_numbers.uniform(0, 6.3))
    stretch = random_numbers.uniform(1.0, 1.4)
    outline = []
    for corner in range(32):
        angle = 2 * math.pi * corner / 32
        scale = 1 + a2 * math.cos(2 * angle + p2) + a3 * math.cos(3 * angle + p3)
        outline.append((centre_x + radius * scale * stretch * math.cos(angle), centre_y + radius * scale * math.sin(angle)))
    return outline


def _draw_button(surface, camera, hold):
    # the FINISH button: red push button on a dark plate, labelled
    centre, radius = camera.point((hold.x, hold.y)), camera.length(hold.radius)
    plate = pygame.Rect(0, 0, int(radius * 3.4), int(radius * 3.4))
    plate.center = centre
    pygame.draw.rect(surface, BUTTON_PLATE_SHADOW, plate.move(3, 4), border_radius=6)
    pygame.draw.rect(surface, BUTTON_PLATE, plate, border_radius=6)
    pygame.draw.circle(surface, BUTTON_RIM, centre, radius + 3)
    pygame.draw.circle(surface, BUTTON, centre, radius)
    text = pygame.font.Font(None, max(18, radius)).render("FINISH", True, HALO, BUTTON_PLATE_SHADOW)
    surface.blit(text, text.get_rect(midbottom=(centre[0], plate.top - 4)))


def _draw_hold(surface, camera, hold, colour, shape_seed):
    centre = camera.point((hold.x, hold.y))
    outline = _blob(random.Random(shape_seed), centre[0], centre[1], camera.length(hold.radius * 1.6))
    shadow = [(x + 3, y + 4) for x, y in outline]
    pygame.draw.polygon(surface, _shade(colour, 0.6), shadow)
    pygame.draw.polygon(surface, colour, outline)
    pygame.draw.polygon(surface, _shade(colour, 0.75), outline, 2)
    pygame.draw.circle(surface, BOLT, (centre[0] + 2, centre[1] + 1), 2)


class Wall:
    """Static drawing of the wall and route, redrawn every frame from a fixed seed."""

    def __init__(self, route, video):
        self.route = route
        random_numbers = random.Random(HOLD_LOOK_SEED)
        self.looks = {hold_id: (random_numbers.choice(HOLD_COLOURS), random_numbers.random())
                      for hold_id in sorted(route.holds)}

    def draw(self, surface, camera):
        """Wall, seams, bolt dots, ropes, holds and the floor mat, as seen by `camera`."""
        surface.fill(WALL)
        view_bottom, view_top = camera.bottom, camera.bottom + camera.height / camera.pixels_per_m
        half_width = camera.width / camera.pixels_per_m / 2
        for seam in range(int(view_bottom / SEAM_PITCH_M), int(view_top / SEAM_PITCH_M) + 2):
            y = camera.point((0, seam * SEAM_PITCH_M))[1]
            pygame.draw.line(surface, SEAM, (0, y), (camera.width, y), 2)
        for i in range(-int(half_width / DOT_PITCH_M) - 1, int(half_width / DOT_PITCH_M) + 2):
            for j in range(max(1, int(view_bottom / DOT_PITCH_M)), int(view_top / DOT_PITCH_M) + 2):
                stagger = DOT_PITCH_M / 2 if j % 2 else 0
                pygame.draw.circle(surface, DOT, camera.point((i * DOT_PITCH_M + stagger, j * DOT_PITCH_M)), 2)
        for x in ROPES_X_M:
            pygame.draw.line(surface, ROPE, camera.point((x, max(0.0, view_bottom))), camera.point((x, view_top)), 3)
        for hold in self.route.holds.values():
            if hold.kind == "button":
                _draw_button(surface, camera, hold)
            elif hold.kind == "foot":
                # small and grey, so hand holds and the jump gaps read clearly
                centre = camera.point((hold.x, hold.y))
                chip = pygame.Rect(centre[0] - camera.length(0.04), centre[1] - camera.length(0.02),
                                   camera.length(0.08), camera.length(0.04))
                pygame.draw.ellipse(surface, FOOT_CHIP, chip)
            else:
                _draw_hold(surface, camera, hold, *self.looks[hold.id])
        floor = camera.point((0, 0))[1]
        if floor < camera.height:
            pygame.draw.rect(surface, MAT, pygame.Rect(0, floor, camera.width, camera.height - floor))
            pygame.draw.line(surface, MAT_SEAM, (0, floor), (camera.width, floor), 4)


def draw_climber(surface, camera, climber, observation):
    """The stickman with a white halo, red joints, and each tip green while it bears weight on a hold.

    climber.segments() is the torso, then (upper, lower) for each limb in limb order."""
    segments = climber.segments()
    torso, roots = segments[0], climber.roots()
    torso_to_roots = [(torso[1] if limb < 2 else torso[0], root) for limb, root in enumerate(roots)]
    bones = torso_to_roots + segments
    head_centre, head_radius = climber.head()
    elbows_and_knees = [segments[1 + 2 * limb][1] if limb < 2 else segments[1 + 2 * limb][0] for limb in range(4)]
    joints = roots + elbows_and_knees
    # halo first, so the figure stands out from the coloured holds
    for start, end in bones:
        pygame.draw.line(surface, HALO, camera.point(start), camera.point(end), 15)
    for joint in joints:
        pygame.draw.circle(surface, HALO, camera.point(joint), 11)
    pygame.draw.circle(surface, HALO, camera.point(head_centre), camera.length(head_radius) + 4)
    for start, end in bones:
        pygame.draw.line(surface, INK, camera.point(start), camera.point(end), 9)
    pygame.draw.circle(surface, HALO, camera.point(head_centre), camera.length(head_radius))
    pygame.draw.circle(surface, INK, camera.point(head_centre), camera.length(head_radius), 6)
    for joint in joints:
        pygame.draw.circle(surface, JOINT, camera.point(joint), 8)
    for tip, hold_id in zip(observation.tips, observation.contacts):
        pygame.draw.circle(surface, INK, camera.point(tip), 11)
        pygame.draw.circle(surface, HELD if hold_id is not None else FREE, camera.point(tip), 8)


def frame(wall, climber, observation, video, label):
    """One video frame: wall, climber and a label bar across the top."""
    camera = Camera(video, observation.torso[1])
    surface = pygame.Surface((video["width"], video["height"]))
    wall.draw(surface, camera)
    draw_climber(surface, camera, climber, observation)
    bar = pygame.Surface((video["width"], 34), pygame.SRCALPHA)
    bar.fill((0, 0, 0, 150))
    surface.blit(bar, (0, 0))
    surface.blit(pygame.font.Font(None, 26).render(label, True, LABEL_TEXT), (12, 9))
    return surface


def write_progression(path, config, route, title, clips, replay):
    """One clip per chosen generation, each ending on its last frame held for one second with its jump status.

    `replay(genome, on_frame)` runs the episode and returns run_episode's result."""
    video, dt = config["video"], config["body"]["dt"]
    wall = Wall(route, video)
    ticks_per_frame = max(1, round(video["playback_speed"] / (video["fps"] * dt)))
    writer = open_video(path, video)
    for clip in clips:
        last_frame = []

        def on_frame(climber, observation):
            if round(observation.t / dt) % ticks_per_frame:
                return
            label = (f"{title}   generation {clip['gen']}   fitness {clip['best_score']:.2f}   "
                     f"t={observation.t:.1f}s   x{video['playback_speed']:g}")
            last_frame[:] = [frame(wall, climber, observation, video, label)]
            send(writer, last_frame[0])

        finish = replay(clip["best_genome"], on_frame)["finish"]
        status = ("FINISH pressed" if finish["top_time"] is not None
                  else f"jumps caught {len(finish['catches'])}/{finish['jumps']}")
        last_frame[0].blit(pygame.font.Font(None, 26).render(status, True, LABEL_TEXT, STATUS_BACKGROUND), (12, 36))
        for _ in range(video["fps"]):
            send(writer, last_frame[0])
    writer.close()


def open_video(path, video):
    """An ffmpeg H.264 writer, primed and ready for send()."""
    writer = imageio_ffmpeg.write_frames(str(path), (video["width"], video["height"]), fps=video["fps"],
                                         codec="libx264", macro_block_size=2)
    writer.send(None)
    return writer


def send(writer, surface):
    """Append one frame to the video."""
    writer.send(pygame.image.tobytes(surface, "RGB"))
