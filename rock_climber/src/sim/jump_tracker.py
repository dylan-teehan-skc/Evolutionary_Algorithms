"""Track jump attempts, confirmed catches, and the finish during a climb."""
import math

from src.controller.interface import JumpProgress
from src.controller.jump import hanging_pose_target
from src.ga.fitness import supported


class JumpTracker:
    """A catch counts once the climber reaches the next checkpoint or presses FINISH."""

    def __init__(self, route, hold_seconds):
        self.route = route
        self.hold_seconds = hold_seconds
        self.armed_jump = None
        self.goal_after_catch = None
        self.pending_catch_time = None
        self.catches = []
        self.closest_miss = None
        self.grip_started = {}
        self.catch_height = self.rise_after_catch = 0.0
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
        return len(jumps) >= 2 and len(self.catches) == len(jumps) - 1 and self.pending_catch_time is None

    def update(self, frame, observation, state, checkpoints_verified, check_now):
        index = len(self.catches)
        jumps = self.route.jump_holds
        if index < len(jumps):
            gate = self.route.checkpoints_before_jump[index]
            if check_now and checkpoints_verified >= gate and self.pending_catch_time is None:
                self.armed_jump = jumps[index]
            if self.armed_jump is not None:
                self._track_hands(observation, state)
            if check_now and checkpoints_verified > gate:
                self._confirm_catch()

        if (self.catches or self.pending_catch_time is not None) and supported(frame):
            rise = observation.torso[1] - self.catch_height
            self.rise_after_catch = max(self.rise_after_catch, rise)

        if self.route.top in frame["placed"][:2]:
            self.top_time = observation.t
            self._confirm_catch()
            return True
        return False

    def _track_hands(self, observation, state):
        move = state.move
        jumping_hand = None
        if move is not None and move.is_jump and move.hold == self.armed_jump:
            jumping_hand = move.limb
            if state.released_at is not None:
                hold = self.route.holds[self.armed_jump]
                distance = math.dist(observation.tips[jumping_hand], (hold.x, hold.y))
                miss = max(0.0, distance - hold.radius)
                if self.closest_miss is None or miss < self.closest_miss:
                    self.closest_miss = miss

        for hand, hold in enumerate(observation.placed[:2]):
            if hold != self.armed_jump:
                self.grip_started.pop(hand, None)
                continue
            if hand not in self.grip_started:
                eligible = hand == jumping_hand or not self.route.finish_requires_jump
                self.grip_started[hand] = observation.t if eligible else None
            since = self.grip_started[hand]
            if since is not None and observation.t - since >= self.hold_seconds - 1e-9:
                self._record_catch(observation)
                return

    def _record_catch(self, observation):
        self.pending_catch_time = observation.t
        self.catch_height = observation.torso[1]
        self.rise_after_catch = 0.0
        self.closest_miss = None
        self.grip_started.clear()
        self.armed_jump = None

        next_index = len(self.catches) + 1
        jumps = self.route.jump_holds
        next_hold = jumps[next_index] if next_index < len(jumps) else self.route.top
        self.goal_after_catch = hanging_pose_target(self.route.holds[next_hold])

    def _confirm_catch(self):
        if self.pending_catch_time is not None:
            self.catches.append(self.pending_catch_time)
            self.pending_catch_time = None

    def summary(self):
        return {
            "time": self.catches[0] if self.catches else None,
            "catches": self.catches,
            "jumps": len(self.route.jump_holds),
            "closest": 0.0 if self.pending_catch_time is not None else self.closest_miss,
            "supported_rise_after_catch": self.rise_after_catch,
            "top_time": self.top_time,
        }
