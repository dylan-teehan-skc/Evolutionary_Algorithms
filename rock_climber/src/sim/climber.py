"""Apply controller commands and observe the simulated climber."""
import math
from dataclasses import dataclass

import pymunk

from src.body.contacts import at_force_cap, can_grip, foot_pushes, foot_slipped, hand_breaks
from src.body.limbs import is_hand
from src.controller.interface import Observation
from src.numeric import limit_to_range
from src.sim.climber_body import ClimberBody, FOOT, LEDGE

SUPPORT_TICKS = 6  # a foot touched within this many control ticks still counts as standing
NEVER_TICK = -99


@dataclass(slots=True)
class HandPin:
    joint: pymunk.PivotJoint
    hold_id: str
    point: tuple
    saturated_substeps: int
    gripped_at: float


class Climber(ClimberBody):
    """The stick figure in pymunk, standing on its route's four start holds."""

    def __init__(self, config, route):
        super().__init__(config, route)
        self.space.on_collision(FOOT, LEDGE, pre_solve=self._pre_solve, post_solve=self._post_solve)

        self.ticks, self.work, self.events = 0, 0.0, []
        self.pins = [None, None]
        self.cool_until = [-1.0, -1.0]
        self.foot_hold = [None, None, None, None]
        self.landed_at = [None] * 4
        self.foot_seen_tick = [NEVER_TICK] * 4
        self.foot_force, self.hand_force = [0.0] * 4, [0.0, 0.0]
        for limb, hold_id in enumerate(route.start):
            if is_hand(limb):
                self._pin(limb, hold_id, gripped_at=-math.inf)  # start holds are settled grips, not catches
            else:
                self.foot_hold[limb], self.landed_at[limb] = hold_id, self.tip(limb)
                self.foot_seen_tick[limb] = 0

    def _pin(self, hand, hold_id, gripped_at=None):
        tip = self.tip(hand)
        joint = pymunk.PivotJoint(self.space.static_body, self.limbs[hand][1], tip)
        joint.max_force = self.route.holds[hold_id].capacity
        self.space.add(joint)
        self.pins[hand] = HandPin(joint, hold_id, tip, 0, self.t if gripped_at is None else gripped_at)

    def grip(self, hand, hold_id):
        """Try to pin the hand to the hold; True if it held."""
        if self.pins[hand] is not None:
            return False
        hold = self.route.holds[hold_id]
        if not can_grip(self.tip(hand), self.tip_speed(hand), hold, self.contact_rules, self.t < self.cool_until[hand]):
            return False
        self._pin(hand, hold_id)
        self.events.append((self.t, hand, "grip", hold_id))
        return True

    def place_foot(self, foot, hold_id):
        """Let the foot stand on this hold's ledge; it is supported only once the ledge pushes it."""
        self.foot_hold[foot], self.landed_at[foot], self.foot_seen_tick[foot] = hold_id, None, NEVER_TICK

    def release(self, limb):
        """Let go: unpin a hand, or take a foot off its ledge."""
        if is_hand(limb) and self.pins[limb] is not None:
            self.space.remove(self.pins[limb].joint)
            self.events.append((self.t, limb, "release", self.pins[limb].hold_id))
            self.pins[limb] = None
        elif not is_hand(limb) and self.foot_hold[limb] is not None:
            self.events.append((self.t, limb, "release", self.foot_hold[limb]))
            self.foot_hold[limb], self.landed_at[limb] = None, None

    def _pre_solve(self, arbiter, space, data):
        foot, ledge = arbiter.shapes
        limb, hold_id = self.foot_of_shape[foot], self.hold_of_ledge[ledge]
        arbiter.process_collision = self.foot_hold[limb] == hold_id and foot_pushes(-arbiter.normal.y, self.contact_rules.foot_min_upward_push)

    def _post_solve(self, arbiter, space, data):
        limb = self.foot_of_shape[arbiter.shapes[0]]
        self.foot_seen_tick[limb] = self.ticks
        if self.landed_at[limb] is None:
            self.landed_at[limb] = self.tip(limb)
            self.events.append((self.t, limb, "stand", self.foot_hold[limb]))
        self.foot_force[limb] = max(self.foot_force[limb], abs(arbiter.total_impulse) / self.substep_seconds)

    def apply(self, command):
        """Carry out a controller Command and step one control tick."""
        for limb in command.release:
            self.release(limb)
        for foot, hold_id in command.place_foot:
            self.place_foot(foot, hold_id)
        for hand, hold_id in command.grip:
            self.grip(hand, hold_id)
        self.step(command.joint_rates, command.slack)

    def step(self, joint_rates, slack=()):
        """One control tick: motors at `joint_rates` (positive raises the joint angle); `slack` limbs get weak motors."""
        motors, dt = self.config["motors"], self.substep_seconds
        for joint, (motor, rate) in enumerate(zip(self.motors, joint_rates)):
            motor.rate = -limit_to_range(rate, -motors["max_speed_rad_per_s"], motors["max_speed_rad_per_s"])
            full = motors["arm_torque_nm" if joint < 4 else "leg_torque_nm"]
            motor.max_force = motors["slack_torque_nm"] if joint // 2 in slack else full
        self.foot_force = [0.0] * 4
        self.hand_force = [0.0, 0.0]
        for _ in range(self.config["physics"]["physics_steps_per_tick"]):
            self.space.step(dt)
            for motor in self.motors:
                torque = motor.impulse / dt
                joint_speed = motor.b.angular_velocity - motor.a.angular_velocity
                self.work += abs(torque * joint_speed) * dt
            self._check_grips()
        self._check_foot_slips()
        self.ticks += 1

    def _check_grips(self):
        for hand, pin in enumerate(self.pins):
            if pin is None:
                continue
            force = pin.joint.impulse / self.substep_seconds
            self.hand_force[hand] = max(self.hand_force[hand], force)
            pin.saturated_substeps = pin.saturated_substeps + 1 if at_force_cap(force, pin.joint.max_force) else 0
            is_fresh_catch = self.t - pin.gripped_at < self.contact_rules.catch_window_seconds
            if hand_breaks(pin.saturated_substeps, math.dist(self.tip(hand), pin.point), self.contact_rules,
                           is_fresh_catch):
                self.space.remove(pin.joint)
                self.pins[hand] = None
                self.cool_until[hand] = self.t + self.contact_rules.regrip_delay_seconds
                self.events.append((self.t, hand, "break", pin.hold_id))

    def _check_foot_slips(self):
        for foot in (2, 3):
            hold_id = self.foot_hold[foot]
            landing = self.landed_at[foot]
            if hold_id is None or landing is None:
                continue
            if foot_slipped(self.tip(foot), landing):
                self.events.append((self.t, foot, "slip", hold_id))
                self.foot_hold[foot], self.landed_at[foot] = None, None

    @property
    def t(self):
        return self.ticks * self.config["physics"]["control_tick_seconds"]

    def observe(self):
        """What the controller sees this tick."""
        joint_angles, joint_speeds = [], []
        for upper, lower, _ in self.limbs:
            for parent, child in ((self.torso, upper), (upper, lower)):
                joint_angles.append(child.angle - parent.angle)
                joint_speeds.append(child.angular_velocity - parent.angular_velocity)
        hands = [None if pin is None else pin.hold_id for pin in self.pins]
        landed = []
        standing = []
        for foot in (2, 3):
            hold = self.foot_hold[foot] if self.landed_at[foot] is not None else None
            landed.append(hold)
            recently_supported = self.ticks - self.foot_seen_tick[foot] <= SUPPORT_TICKS
            standing.append(hold if recently_supported else None)

        tips = [self.tip(limb) for limb in range(4)]
        anchors = tips.copy()
        for hand, pin in enumerate(self.pins):
            if pin is not None:
                anchors[hand] = pin.point
        return Observation(
            t=self.t,
            torso=(self.torso.position.x, self.torso.position.y, self.torso.angle),
            torso_velocity=(self.torso.velocity.x, self.torso.velocity.y, self.torso.angular_velocity),
            joint_angles=joint_angles, joint_speeds=joint_speeds,
            tips=tips,
            contacts=hands + standing,
            placed=hands + landed,
            anchors=anchors,
            loads=self.hand_force + self.foot_force[2:],
        )
