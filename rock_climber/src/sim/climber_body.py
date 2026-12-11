"""Build the climber and ledges in Pymunk and read their geometry."""
import math

import pymunk

from src.body.contacts import ContactRules, LEDGE_RADIUS
from src.body.limbs import is_hand, limb_points, limb_root, limb_specs
from src.body.pose_search import angles_for, contact_targets, start_pose

FOOT, LEDGE = 1, 2
FOOT_FILTER = pymunk.ShapeFilter(categories=0b01, mask=0b10)  # feet touch ledges only, never each other
LEDGE_FILTER = pymunk.ShapeFilter(categories=0b10, mask=0b01)


class ClimberBody:
    def __init__(self, config, route):
        self.config = config
        self.route = route
        physics, body, motors = config["physics"], config["body_proportions"], config["motors"]
        self.contact_rules = ContactRules(**config["contacts"])
        self.substep_seconds = physics["control_tick_seconds"] / physics["physics_steps_per_tick"]
        self.specs = limb_specs(body, config["joint_limits_rad"])
        pose = start_pose(self.specs, route, body["foot_radius_m"])
        if pose is None:
            raise ValueError(f"route {route.name}: no torso pose reaches all four start holds")
        holds = dict(enumerate(route.start))
        targets = contact_targets(route, holds, body["foot_radius_m"])
        start_angles = angles_for(self.specs, targets, pose)

        space = pymunk.Space()
        space.gravity = (0, physics["gravity_m_per_s2"])
        space.iterations = physics["solver_iterations"]
        self.space, self.half_length = space, {}

        x, y, angle = pose
        up = (-math.sin(angle), math.cos(angle))
        half_torso = body["torso"]["length_m"] / 2
        bottom = (x - up[0] * half_torso, y - up[1] * half_torso)
        top = (x + up[0] * half_torso, y + up[1] * half_torso)
        self.torso = self._segment(body["torso"], bottom, top, angle)
        self.parts = [self.torso]
        self.motors = []
        self.limbs = []
        self.foot_of_shape = {}
        for limb, spec in enumerate(self.specs):
            self._add_limb(limb, spec, pose, start_angles[limb], body, motors)

        self.hold_of_ledge = {}
        for hold in route.holds.values():
            ledge = pymunk.Segment(space.static_body, (hold.x - hold.radius, hold.y),
                                   (hold.x + hold.radius, hold.y), LEDGE_RADIUS)
            ledge.collision_type, ledge.filter, ledge.friction = LEDGE, LEDGE_FILTER, 1.0
            space.add(ledge)
            self.hold_of_ledge[ledge] = hold.id

    def _segment(self, part, start, end, angle):
        mass, length = part["mass_kg"], part["length_m"]
        bone = pymunk.Body(mass, pymunk.moment_for_segment(mass, (0, -length / 2), (0, length / 2), 0.0))
        bone.position, bone.angle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2), angle
        self.space.add(bone)
        self.half_length[bone] = length / 2
        return bone

    def _add_limb(self, limb, spec, pose, angles, body, motors):
        space = self.space
        angle = pose[2]
        arm = is_hand(limb)
        q1, q2 = angles
        middle, tip = limb_points(pose, spec, q1, q2)
        root = limb_root(pose, spec)
        upper = self._segment(body["upper_arm" if arm else "thigh"], root, middle, angle + q1)
        lower = self._segment(body["forearm" if arm else "shin"], middle, tip, angle + q1 + q2)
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

    def tip(self, limb):
        """World position of a hand or foot."""
        _, lower, sign = self.limbs[limb]
        return tuple(lower.local_to_world((0, sign * self.half_length[lower])))

    def tip_speed(self, limb):
        """Speed of a hand or foot."""
        _, lower, sign = self.limbs[limb]
        return abs(lower.velocity_at_local_point((0, sign * self.half_length[lower])))

    def segments(self):
        """(start, end) of every bone: torso, then upper and lower per limb."""
        segments = []
        for bone in self.parts:
            half = self.half_length[bone]
            start = bone.local_to_world((0, -half))
            end = bone.local_to_world((0, half))
            segments.append((tuple(start), tuple(end)))
        return segments

    def head(self):
        """(centre, radius) of the head."""
        radius = self.config["body_proportions"]["head_radius_m"]
        return tuple(self.torso.local_to_world((0, self.half_length[self.torso] + radius))), radius

    def roots(self):
        """Shoulder and hip points."""
        pose = (self.torso.position.x, self.torso.position.y, self.torso.angle)
        return [limb_root(pose, spec) for spec in self.specs]
