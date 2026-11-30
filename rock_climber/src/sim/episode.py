"""One climb of the final wall: step the controller in the pymunk body and record a compact trace.

A climb ends on a fall, a stall, a numerical blow-up, the time limit, or a press of the FINISH button.
"""
import math
from dataclasses import replace
from functools import cache, partial

from src.controller.control import HANG_BELOW_HOLD_M, control, make_world, start
from src.controller.genome import decode
from src.controller.interface import JumpProgress
from src.controller.jump import final_jump_style
from src.scoring.fitness import checkpoint_step, finish_grip, score, supported
from src.sim.climber import Climber

STALL_GAIN_M = 0.02  # new supported torso height that counts as progress for the stall stop
HEIGHT_BAND_M = 0.2  # MAP-Elites cell height band
CHECK_EVERY_TICKS = 15  # arming a jump and proving a catch only need checking now and then


class JumpTracker:
    """Follows the jumps in order: arms the next one, proves each catch, and keeps the near-miss record.

    A catch waits as pending until the first checkpoint above its jump is verified, so a touch that rips out
    earns only near-miss credit."""

    def __init__(self, route, hold_seconds):
        self.route, self.hold_seconds = route, hold_seconds
        self.armed_jump = None
        self.goal_after_catch = None
        self.pending_catch = None  # (time, jump index)
        self.catches = []
        self.closest_miss = None
        self.grip_since, self.gripped_by_jump = [None, None], [False, False]
        self.catch_height = self.rise_after_catch = 0.0
        self.press_since = [None, None]
        self.top_time = None

    def progress(self):
        """What the controller is told about the jumps."""
        return JumpProgress(self.armed_jump, self.goal_after_catch)

    @property
    def last_jump_armed(self):
        jumps = self.route.jump_holds
        return len(jumps) >= 2 and self.armed_jump == jumps[-1]

    @property
    def setting_up_last_jump(self):
        jumps = self.route.jump_holds
        return len(jumps) >= 2 and len(self.catches) == len(jumps) - 1 and self.pending_catch is None

    def update(self, frame, observation, state, checkpoints_verified, check_now):
        """Advance by one tick; True once the FINISH button is pressed."""
        jumps, gates = self.route.jump_holds, self.route.checkpoints_before_jump
        if (check_now and self.pending_catch is None and len(self.catches) < len(jumps) and self.armed_jump is None
                and checkpoints_verified >= gates[len(self.catches)]):
            self.armed_jump = jumps[len(self.catches)]
        if self.armed_jump is not None:
            self._follow_attempt(frame, observation, state.move, state.released_at)
        if check_now and self.pending_catch is not None and checkpoints_verified >= gates[self.pending_catch[1]] + 1:
            self.catches.append(self.pending_catch[0])
            self.pending_catch = None
        if (self.catches or self.pending_catch) and supported(frame):
            self.rise_after_catch = max(self.rise_after_catch, observation.torso[1] - self.catch_height)
        if finish_grip(self.press_since, frame, self.route.top, 0.0):
            self.top_time = observation.t
            if self.pending_catch is not None:  # pressing FINISH from the last jump proves that catch
                self.catches.append(self.pending_catch[0])
                self.pending_catch = None
            return True
        return False

    def _follow_attempt(self, frame, observation, move, released_at):
        target, holds = self.armed_jump, self.route.holds
        jumping = move is not None and move.is_jump and move.hold == target
        if jumping and released_at is not None:
            hold = holds[target]
            miss = max(0.0, math.dist(observation.tips[move.limb], (hold.x, hold.y)) - hold.radius)
            self.closest_miss = miss if self.closest_miss is None else min(self.closest_miss, miss)
        for hand, hold_id in enumerate(observation.placed[:2]):
            if hold_id != target:
                self.gripped_by_jump[hand] = False
            elif self.grip_since[hand] is None:
                self.gripped_by_jump[hand] = jumping and move.limb == hand
        if not finish_grip(self.grip_since, frame, target, self.hold_seconds):
            return
        caught_by_jump = any(by_jump and since is not None and observation.t - since >= self.hold_seconds - 1e-9
                             for by_jump, since in zip(self.gripped_by_jump, self.grip_since))
        if caught_by_jump or not self.route.finish_requires_jump:
            index = len(self.catches)
            self.pending_catch = (observation.t, index)
            self.catch_height, self.rise_after_catch, self.closest_miss = observation.torso[1], 0.0, None
            self.grip_since, self.gripped_by_jump = [None, None], [False, False]
            jumps = self.route.jump_holds
            following = holds[jumps[index + 1]] if index + 1 < len(jumps) else holds[self.route.top]
            self.armed_jump = None
            self.goal_after_catch = (following.x, following.y - HANG_BELOW_HOLD_M)

    def summary(self):
        """The run's jump record."""
        if self.pending_catch is not None:  # touched but never established: near-miss credit only
            self.closest_miss = 0.0
        return {"time": self.catches[0] if self.catches else None, "catches": self.catches,
                "jumps": len(self.route.jump_holds), "closest": self.closest_miss,
                "supported_rise_after_catch": self.rise_after_catch, "top_time": self.top_time}


def style_for(style, jump_armed, last_jump_armed, setting_up_last_jump):
    """The style for this tick: jumps only once one is armed, plus the evolved tuning of the last jump."""
    if last_jump_armed:
        style = final_jump_style(style)
    if not jump_armed:
        style = replace(style, jump_willingness=0.0)
    if setting_up_last_jump:
        style = replace(style, foot_move_bonus=style.foot_move_bonus * (1 - style.final_jump_foot_bonus_cut))
    return style


def stop_reason(episode_config, observation, start_height, hands_free_seconds, last_gain_time):
    """'stall', 'fall' or None."""
    stall_seconds = episode_config.get("stall_seconds")
    if stall_seconds and observation.t - last_gain_time > stall_seconds:
        return "stall"
    if (hands_free_seconds > episode_config["hands_free_seconds"]
            or start_height - observation.torso[1] > episode_config["fall_drop"]):
        return "fall"
    return None


def run_episode(config, route, genes, on_frame=None):
    """Climb `route` with this genome; on_frame(climber, observation) is called every tick (for video)."""
    climber = Climber(config, route)
    world, style = make_world(config, route), decode(genes)
    dt, fitness_config = config["body"]["dt"], config["fitness"]
    choose_style = cache(partial(style_for, style))
    observation = climber.observe()
    state, start_height = start(observation), observation.torso[1]
    tracker = JumpTracker(route, fitness_config["hold_seconds"])
    trace, end, checkpoint_times, checkpoint_since = [], "time", [], None
    hands_free_seconds = 0.0
    best_height, best_height_time = start_height, 0.0
    for _ in range(round(route.seconds / dt)):
        observation = climber.observe()
        if not all(math.isfinite(value) for value in (*observation.torso, *observation.torso_velocity)):
            end = "non_finite"
            break
        frame = {"t": observation.t, "torso": observation.torso[:2], "speed": math.hypot(*observation.torso_velocity[:2]),
                 "placed": tuple(observation.placed)}
        trace.append(frame)
        checkpoint_since = checkpoint_step(frame, route.checkpoints, fitness_config, checkpoint_times, checkpoint_since)
        if on_frame:
            on_frame(climber, observation)
        hands_free = observation.placed[0] is None and observation.placed[1] is None
        hands_free_seconds = hands_free_seconds + dt if hands_free else 0.0
        if supported(frame) and observation.torso[1] > best_height + STALL_GAIN_M:
            best_height, best_height_time = observation.torso[1], observation.t
        reason = stop_reason(config["episode"], observation, start_height, hands_free_seconds, best_height_time)
        if reason:
            end = reason
            if reason == "fall" and on_frame:  # video only: keep showing the fall; not part of the scored trace
                for _ in range(round(config["video"]["fall_seconds"] / dt)):
                    climber.step([0.0] * 8)
                    on_frame(climber, climber.observe())
            break
        if tracker.update(frame, observation, state, len(checkpoint_times), len(trace) % CHECK_EVERY_TICKS == 0):
            end = "top"
            break
        tick_style = choose_style(tracker.armed_jump is not None, tracker.last_jump_armed, tracker.setting_up_last_jump)
        state, command = control(tick_style, world, state, observation, tracker.progress())
        climber.apply(command)
    return {"trace": trace, "end": end, "seconds": route.seconds, "work": climber.work,
            "breaks": sum(event[2] == "break" for event in climber.events), "events": climber.events,
            "moves": state.move_log, "checkpoint_times": checkpoint_times,
            "finish": tracker.summary()}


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
