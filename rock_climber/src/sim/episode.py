"""Run one climb and score its recorded progress."""
import math
from dataclasses import replace

from src.controller.control import control, make_world, start
from src.controller.genome import decode
from src.controller.jump import final_jump_style
from src.ga.fitness import checkpoint_step, score, supported
from src.sim.climber import Climber
from src.sim.jump_tracker import JumpTracker

STALL_GAIN_M = 0.02
HEIGHT_BAND_M = 0.2
JUMP_CHECK_INTERVAL = 15


def style_for(style, jumps):
    if jumps.last_jump_armed:
        style = final_jump_style(style)
    if jumps.armed_jump is None:
        style = replace(style, jump_willingness=0.0)
    if jumps.setting_up_last_jump:
        foot_bonus = style.foot_move_bonus * (1 - style.final_jump_foot_bonus_cut)
        style = replace(style, foot_move_bonus=foot_bonus)
    return style


class ClimbProgress:
    def __init__(self, start_height):
        self.trace = []
        self.checkpoint_times = []
        self.checkpoint_since = None
        self.start_height = start_height
        self.best_height = start_height
        self.last_gain_time = 0.0
        self.hands_free_seconds = 0.0

    def record(self, observation, checkpoints, fitness):
        frame = {
            "t": observation.t,
            "torso": observation.torso[:2],
            "speed": math.hypot(*observation.torso_velocity[:2]),
            "placed": tuple(observation.placed),
        }
        self.trace.append(frame)
        self.checkpoint_since = checkpoint_step(
            frame, checkpoints, fitness, self.checkpoint_times, self.checkpoint_since
        )
        return frame

    def stop_reason(self, frame, dt, limits):
        left_hand, right_hand = frame["placed"][:2]
        if left_hand is None and right_hand is None:
            self.hands_free_seconds += dt
        else:
            self.hands_free_seconds = 0.0

        height = frame["torso"][1]
        if supported(frame) and height > self.best_height + STALL_GAIN_M:
            self.best_height = height
            self.last_gain_time = frame["t"]

        stall_seconds = limits.get("stall_seconds")
        if stall_seconds and frame["t"] - self.last_gain_time > stall_seconds:
            return "stall"
        if self.hands_free_seconds > limits["hands_free_seconds"]:
            return "fall"
        if self.start_height - height > limits["fall_distance_m"]:
            return "fall"
        return None


def run_episode(config, route, genes, on_frame=None):
    """Climb `route` with this genome; on_frame(climber, observation) is called every tick (for video)."""
    climber = Climber(config, route)
    world = make_world(config, route)
    style = decode(genes)
    dt = config["physics"]["control_tick_seconds"]
    fitness_config = config["fitness"]
    observation = climber.observe()
    state = start(observation)
    progress = ClimbProgress(observation.torso[1])
    jumps = JumpTracker(route, fitness_config["checkpoint_hold_seconds"])
    end = "time"

    for tick in range(1, round(route.seconds / dt) + 1):
        observation = climber.observe()
        if not all(math.isfinite(value) for value in (*observation.torso, *observation.torso_velocity)):
            end = "non_finite"
            break
        frame = progress.record(observation, route.checkpoints, fitness_config)
        if on_frame:
            on_frame(climber, observation)

        reason = progress.stop_reason(frame, dt, config["episode"])
        if reason:
            end = reason
            break

        check_jump = tick % JUMP_CHECK_INTERVAL == 0
        if jumps.update(frame, observation, state, len(progress.checkpoint_times), check_jump):
            end = "top"
            break
        tick_style = style_for(style, jumps)
        state, command = control(tick_style, world, state, observation, jumps.progress())
        climber.apply(command)

    if end == "fall" and on_frame:
        for _ in range(round(config["video"]["fall_replay_seconds"] / dt)):
            climber.step([0.0] * 8)
            on_frame(climber, climber.observe())

    return {
        "trace": progress.trace,
        "end": end,
        "seconds": route.seconds,
        "work": climber.work,
        "breaks": sum(event[2] == "break" for event in climber.events),
        "events": climber.events,
        "moves": state.move_log,
        "checkpoint_times": progress.checkpoint_times,
        "finish": jumps.summary(),
    }


def evaluate(config, route, genes):
    """Fitness of one climb."""
    return score(run_episode(config, route, genes), route.checkpoints, config["fitness"])


def map_elites_cell(run):
    """MAP-Elites cell of a climb: (jumps caught, band of the highest supported torso height)."""
    highest = max((frame["torso"][1] for frame in run["trace"] if supported(frame)), default=0.0)
    return len(run["finish"]["catches"]), int(highest / HEIGHT_BAND_M)


def evaluate_qd(config, route, genes):
    """(score, MAP-Elites cell) from one climb."""
    run = run_episode(config, route, genes)
    return score(run, route.checkpoints, config["fitness"]), map_elites_cell(run)
