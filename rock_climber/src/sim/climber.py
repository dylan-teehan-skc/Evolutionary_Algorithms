"""The pymunk body: builds the stick figure on the wall, applies commands, steps physics and reports observations.

Every decision lives in the pure folders (body, controller); this shell only moves and reads pymunk.
"""
import math
from dataclasses import dataclass

import pymunk

from src.body.contacts import LEDGE_RADIUS, ContactRules, at_force_cap, can_grip, foot_pushes, foot_slipped, hand_breaks
from src.body.limbs import is_hand, limb_points, limb_root, limb_specs
from src.body.pose_search import angles_for, contact_targets, start_pose
from src.controller.interface import Observation
from src.numeric import limit_to_range

FOOT, LEDGE = 1, 2
FOOT_FILTER = pymunk.ShapeFilter(categories=0b01, mask=0b10)  # feet touch ledges only, never each other
LEDGE_FILTER = pymunk.ShapeFilter(categories=0b10, mask=0b01)
SUPPORT_TICKS = 6  # a foot touched within this many control ticks still counts as standing
NEVER_TICK = -99


@dataclass(slots=True)
class HandPin:
    joint: pymunk.PivotJoint
    hold_id: str
    point: tuple
    saturated_substeps: int
    gripped_at: float


class Climber:
    """The stick figure in pymunk, standing on its route's four start holds."""

    def __init__(self, config, route):
        self.config, self.route = config, route
        physics, body, motors = config["physics"], config["body_proportions"], config["motors"]
        self.contact_rules = ContactRules(**config["contacts"])
        self.substep_seconds = physics["control_tick_seconds"] / physics["physics_steps_per_tick"]
        self.specs = limb_specs(body, config["joint_limits_rad"])
        pose = start_pose(self.specs, route, body["foot_radius_m"])
        if pose is None:
            raise ValueError(f"route {route.name}: no torso pose reaches all four start holds")
        start_angles = angles_for(self.specs, contact_targets(route, dict(enumerate(route.start)), body["foot_radius_m"]), pose)

        space = pymunk.Space()
        space.gravity = (0, physics["gravity_m_per_s2"])
        space.iterations = physics["solver_iterations"]
        self.space, self.half_length = space, {}

        def segment(part, start, end, angle):
            mass, length = part["mass_kg"], part["length_m"]
            bone = pymunk.Body(mass, pymunk.moment_for_segment(mass, (0, -length / 2), (0, length / 2), 0.0))
            bone.position, bone.angle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2), angle
            space.add(bone)
            self.half_length[bone] = length / 2
            return bone

        x, y, angle = pose
        up = (-math.sin(angle), math.cos(angle))
        half_torso = body["torso"]["length_m"] / 2
        self.torso = segment(body["torso"], (x - up[0] * half_torso, y - up[1] * half_torso),
                             (x + up[0] * half_torso, y + up[1] * half_torso), angle)
        self.parts, self.motors, self.limbs, self.foot_of_shape = [self.torso], [], [], {}
        for limb, spec in enumerate(self.specs):
            arm = is_hand(limb)
            q1, q2 = start_angles[limb]
            middle, tip = limb_points(pose, spec, q1, q2)
            root = limb_root(pose, spec)
            upper = segment(body["upper_arm" if arm else "thigh"], root, middle, angle + q1)
            lower = segment(body["forearm" if arm else "shin"], middle, tip, angle + q1 + q2)
            self.parts += [upper, lower]
            self.limbs.append((upper, lower, 1 if arm else -1))  # far end at local +y for arms, -y for legs
            force = motors["arm_torque_nm" if arm else "leg_torque_nm"]
            for joint, (parent, child, at) in enumerate(((self.torso, upper, root), (upper, lower, middle))):
                low, high = spec.joint_limits[joint]
                motor = pymunk.SimpleMotor(parent, child, 0.0)
                motor.max_force = force
                space.add(pymunk.PivotJoint(parent, child, at), pymunk.RotaryLimitJoint(parent, child, low, high), motor)
                self.motors.append(motor)
            # the two joint limits alone would let the forearm or shin fold through the torso
            space.add(pymunk.RotaryLimitJoint(self.torso, lower, *spec.tip_limits))
            if not arm:
                foot = pymunk.Circle(lower, body["foot_radius_m"], (0, -self.half_length[lower]))
                foot.collision_type, foot.filter, foot.friction = FOOT, FOOT_FILTER, self.contact_rules.foot_friction
                space.add(foot)
                self.foot_of_shape[foot] = limb

        self.hold_of_ledge = {}
        for hold in route.holds.values():
            ledge = pymunk.Segment(space.static_body, (hold.x - hold.radius, hold.y),
                                   (hold.x + hold.radius, hold.y), LEDGE_RADIUS)
            ledge.collision_type, ledge.filter, ledge.friction = LEDGE, LEDGE_FILTER, 1.0
            space.add(ledge)
            self.hold_of_ledge[ledge] = hold.id
        space.on_collision(FOOT, LEDGE, pre_solve=self._pre_solve, post_solve=self._post_solve)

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
                self.work += abs(motor.impulse / dt * (motor.b.angular_velocity - motor.a.angular_velocity)) * dt
            for hand, pin in enumerate(self.pins):
                if pin is None:
                    continue
                force = pin.joint.impulse / dt
                self.hand_force[hand] = max(self.hand_force[hand], force)
                pin.saturated_substeps = pin.saturated_substeps + 1 if at_force_cap(force, pin.joint.max_force) else 0
                is_fresh_catch = self.t - pin.gripped_at < self.contact_rules.catch_window_seconds
                if hand_breaks(pin.saturated_substeps, math.dist(self.tip(hand), pin.point), self.contact_rules,
                               is_fresh_catch):
                    self.space.remove(pin.joint)
                    self.pins[hand] = None
                    self.cool_until[hand] = self.t + self.contact_rules.regrip_delay_seconds
                    self.events.append((self.t, hand, "break", pin.hold_id))
        for foot in (2, 3):
            hold_id = self.foot_hold[foot]
            if hold_id is not None and self.landed_at[foot] is not None and foot_slipped(self.tip(foot), self.landed_at[foot]):
                self.events.append((self.t, foot, "slip", hold_id))
                self.foot_hold[foot], self.landed_at[foot] = None, None
        self.ticks += 1

    @property
    def t(self):
        return self.ticks * self.config["physics"]["control_tick_seconds"]

    def tip(self, limb):
        """World position of a hand or foot."""
        _, lower, sign = self.limbs[limb]
        return tuple(lower.local_to_world((0, sign * self.half_length[lower])))

    def tip_speed(self, limb):
        """Speed of a hand or foot."""
        _, lower, sign = self.limbs[limb]
        return abs(lower.velocity_at_local_point((0, sign * self.half_length[lower])))

    def observe(self):
        """What the controller sees this tick."""
        joint_angles, joint_speeds = [], []
        for upper, lower, _ in self.limbs:
            for parent, child in ((self.torso, upper), (upper, lower)):
                joint_angles.append(child.angle - parent.angle)
                joint_speeds.append(child.angular_velocity - parent.angular_velocity)
        hands = [None if pin is None else pin.hold_id for pin in self.pins]
        standing = [hold_id if self.landed_at[foot] is not None and self.ticks - self.foot_seen_tick[foot] <= SUPPORT_TICKS
                    else None for foot, hold_id in enumerate(self.foot_hold)][2:]
        landed = [hold_id if self.landed_at[foot] is not None else None for foot, hold_id in enumerate(self.foot_hold)][2:]
        return Observation(
            t=self.t,
            torso=(self.torso.position.x, self.torso.position.y, self.torso.angle),
            torso_velocity=(self.torso.velocity.x, self.torso.velocity.y, self.torso.angular_velocity),
            joint_angles=joint_angles, joint_speeds=joint_speeds,
            tips=[self.tip(limb) for limb in range(4)],
            contacts=hands + standing,
            placed=hands + landed,
            anchors=[tuple(self.pins[limb].point) if is_hand(limb) and self.pins[limb] is not None else self.tip(limb)
                     for limb in range(4)],
            loads=self.hand_force + self.foot_force[2:],
        )

    def segments(self):
        """(start, end) of every bone: torso, then upper and lower per limb."""
        return [(tuple(bone.local_to_world((0, -self.half_length[bone]))), tuple(bone.local_to_world((0, self.half_length[bone]))))
                for bone in self.parts]

    def head(self):
        """(centre, radius) of the head."""
        radius = self.config["body_proportions"]["head_radius_m"]
        return tuple(self.torso.local_to_world((0, self.half_length[self.torso] + radius))), radius

    def roots(self):
        """Shoulder and hip points."""
        pose = (self.torso.position.x, self.torso.position.y, self.torso.angle)
        return [limb_root(pose, spec) for spec in self.specs]

    def mass(self):
        """Total body mass in kg."""
        return sum(part.mass for part in self.parts)
