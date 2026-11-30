import math

import pymunk

from src.body.contacts import LEDGE_RADIUS, can_grip, foot_pushes, foot_slipped, hand_breaks, saturated
from src.body.kinematics import limb_points, limb_root
from src.body.limbs import limb_specs
from src.body.pose_search import angles_for, start_pose, targets
from src.numeric import clamp

FOOT, LEDGE = 1, 2
FOOT_FILTER = pymunk.ShapeFilter(categories=0b01, mask=0b10)  # feet touch ledges only, never each other
LEDGE_FILTER = pymunk.ShapeFilter(categories=0b10, mask=0b01)
SUPPORT_TICKS = 6  # a foot touched within this many control ticks still counts as standing


class Climber:
    # humble shell: builds, steps and reads pymunk; every decision lives in the pure folders (body, controller)
    def __init__(self, config, route):
        self.config, self.route = config, route
        body, c = config["body"], config["contacts"]
        self.c, self.h = c, body["dt"] / body["substeps"]
        self.specs = limb_specs(body)
        pose = start_pose(self.specs, route, body["foot_radius"])
        if pose is None:
            raise ValueError(f"route {route['name']}: no torso pose reaches all four start holds")
        q = angles_for(self.specs, targets(route, dict(enumerate(route["start"])), body["foot_radius"]), pose)

        space = pymunk.Space()
        space.gravity = (0, body["gravity"])
        space.iterations = body["solver_iterations"]
        self.space, self.half = space, {}

        def segment(spec, a, b, angle):
            mass, length = spec["mass"], spec["length"]
            seg = pymunk.Body(mass, pymunk.moment_for_segment(mass, (0, -length / 2), (0, length / 2), 0.0))
            seg.position, seg.angle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), angle
            space.add(seg)
            self.half[seg] = length / 2
            return seg

        x, y, th = pose
        up = (-math.sin(th), math.cos(th))
        t2 = body["torso"]["length"] / 2
        self.torso = segment(body["torso"], (x - up[0] * t2, y - up[1] * t2), (x + up[0] * t2, y + up[1] * t2), th)
        self.parts, self.motors, self.limbs, self._feet = [self.torso], [], [], {}
        for i, spec in enumerate(self.specs):
            arm = i < 2
            q1, q2 = q[i]
            mid, tip = limb_points(pose, spec, q1, q2)
            r = limb_root(pose, spec)
            upper = segment(body["upper_arm" if arm else "thigh"], r, mid, th + q1)
            lower = segment(body["forearm" if arm else "shin"], mid, tip, th + q1 + q2)
            self.parts += [upper, lower]
            self.limbs.append((upper, lower, 1 if arm else -1))  # far end at local +y for arms, -y for legs
            force = body["arm_motor_max_force" if arm else "leg_motor_max_force"]
            for k, (parent, child, at) in enumerate(((self.torso, upper, r), (upper, lower, mid))):
                lo, hi = spec.joint_limits[k]
                motor = pymunk.SimpleMotor(parent, child, 0.0)
                motor.max_force = force
                space.add(pymunk.PivotJoint(parent, child, at), pymunk.RotaryLimitJoint(parent, child, lo, hi), motor)
                self.motors.append(motor)
            # forearm/shin-to-torso limit: the anatomy the two joint limits alone allow to break
            space.add(pymunk.RotaryLimitJoint(self.torso, lower, *spec.tip_limits))
            if not arm:
                foot = pymunk.Circle(lower, body["foot_radius"], (0, -self.half[lower]))
                foot.collision_type, foot.filter, foot.friction = FOOT, FOOT_FILTER, c["foot_friction"]
                space.add(foot)
                self._feet[foot] = i

        self._ledges = {}
        for hold in route["holds"].values():
            ledge = pymunk.Segment(space.static_body, (hold["x"] - hold["r"], hold["y"]),
                                   (hold["x"] + hold["r"], hold["y"]), LEDGE_RADIUS)
            ledge.collision_type, ledge.filter, ledge.friction = LEDGE, LEDGE_FILTER, 1.0
            space.add(ledge)
            self._ledges[ledge] = hold["id"]
        space.on_collision(FOOT, LEDGE, pre_solve=self._pre_solve, post_solve=self._post_solve)

        self.ticks, self.work, self.events = 0, 0.0, []
        self.pins = [None, None]  # (PivotJoint, hold id, pin point, saturated run) per hand
        self.cool_until = [-1.0, -1.0]
        self.foot_hold = [None, None, None, None]  # hold each foot may stand on (collision enabled)
        self.landed = [None] * 4  # where a foot first stood on its ledge since it was placed (its anchor)
        self.foot_seen = [-99, -99, -99, -99]  # last tick each foot was pushed by its ledge
        self.foot_force, self.hand_force = [0.0] * 4, [0.0, 0.0]
        for i, h in enumerate(route["start"]):
            if i < 2:
                self._pin(i, h, since=-math.inf)  # start holds are settled grips, not catches
            else:
                self.foot_hold[i], self.landed[i] = h, self.tip(i)
                self.foot_seen[i] = 0

    # -- contacts ---------------------------------------------------------------------------------
    def _pin(self, i, hid, since=None):
        tip = self.tip(i)
        joint = pymunk.PivotJoint(self.space.static_body, self.limbs[i][1], tip)
        joint.max_force = self.route["holds"][hid]["capacity"]
        self.space.add(joint)
        self.pins[i] = [joint, hid, tip, 0, self.t if since is None else since]

    def grip(self, i, hid):
        # a hand asks to grip a hold; returns True if the pin was made
        if self.pins[i] is not None:
            return False
        hold = self.route["holds"][hid]
        if not can_grip(self.tip(i), self.tip_speed(i), hold, self.c, self.t < self.cool_until[i]):
            return False
        self._pin(i, hid)
        self.events.append((self.t, i, "grip", hid))
        return True

    def place_foot(self, i, hid):
        # a foot may now stand on this hold's ledge; it is supported only once the ledge pushes it
        self.foot_hold[i], self.landed[i], self.foot_seen[i] = hid, None, -99

    def release(self, i):
        if i < 2 and self.pins[i] is not None:
            self.space.remove(self.pins[i][0])
            self.events.append((self.t, i, "release", self.pins[i][1]))
            self.pins[i] = None
        elif i >= 2 and self.foot_hold[i] is not None:
            self.events.append((self.t, i, "release", self.foot_hold[i]))
            self.foot_hold[i], self.landed[i] = None, None

    def _pre_solve(self, arb, space, data):
        foot, ledge = arb.shapes
        i, hid = self._feet[foot], self._ledges[ledge]
        arb.process_collision = self.foot_hold[i] == hid and foot_pushes(-arb.normal.y, self.c)

    def _post_solve(self, arb, space, data):
        i = self._feet[arb.shapes[0]]
        self.foot_seen[i] = self.ticks
        if self.landed[i] is None:
            self.landed[i] = self.tip(i)
            self.events.append((self.t, i, "stand", self.foot_hold[i]))
        self.foot_force[i] = max(self.foot_force[i], abs(arb.total_impulse) / self.h)

    # -- stepping ---------------------------------------------------------------------------------
    def step(self, rates, slack=()):
        # rates: one per joint in JOINTS order, positive raises the joint angle; slack limbs get weak motors
        body = self.config["body"]
        for j, (m, r) in enumerate(zip(self.motors, rates)):
            m.rate = -clamp(r, -body["motor_max_rate"], body["motor_max_rate"])
            full = body["arm_motor_max_force" if j < 4 else "leg_motor_max_force"]
            m.max_force = body["slack_motor_force"] if j // 2 in slack else full
        self.foot_force = [0.0] * 4
        self.hand_force = [0.0, 0.0]
        for _ in range(body["substeps"]):
            self.space.step(self.h)
            for m in self.motors:
                self.work += abs(m.impulse / self.h * (m.b.angular_velocity - m.a.angular_velocity)) * self.h
            for i, pin in enumerate(self.pins):
                if pin is None:
                    continue
                force = pin[0].impulse / self.h
                self.hand_force[i] = max(self.hand_force[i], force)
                pin[3] = pin[3] + 1 if saturated(force, pin[0].max_force) else 0
                fresh = self.t - pin[4] < self.c["catch_seconds"]
                if hand_breaks(pin[3], math.dist(self.tip(i), pin[2]), self.c, fresh):
                    self.space.remove(pin[0])
                    self.pins[i] = None
                    self.cool_until[i] = self.t + self.c["cooldown"]
                    self.events.append((self.t, i, "break", pin[1]))
        for i in (2, 3):
            h = self.foot_hold[i]
            if h is not None and self.landed[i] is not None and foot_slipped(self.tip(i), self.landed[i]):
                self.events.append((self.t, i, "slip", h))
                self.foot_hold[i], self.landed[i] = None, None
        self.ticks += 1

    # -- reading ----------------------------------------------------------------------------------
    @property
    def t(self):
        return self.ticks * self.config["body"]["dt"]

    def tip(self, i):
        upper, lower, sign = self.limbs[i]
        return tuple(lower.local_to_world((0, sign * self.half[lower])))

    def tip_speed(self, i):
        upper, lower, sign = self.limbs[i]
        return abs(lower.velocity_at_local_point((0, sign * self.half[lower])))

    def contacts(self):
        hands = [None if p is None else p[1] for p in self.pins]
        feet = [h if h is not None and self.landed[i] is not None and self.ticks - self.foot_seen[i] <= SUPPORT_TICKS else None
                for i, h in enumerate(self.foot_hold)][2:]
        return hands + feet

    def placed(self):
        # holds each limb is on, loaded or not: hands pinned, feet landed on their ledge and not slipped
        hands = [None if p is None else p[1] for p in self.pins]
        return hands + [h if self.landed[i] is not None else None for i, h in enumerate(self.foot_hold)][2:]

    def anchors(self):
        # where each placed limb is held: a hand's pin; a foot is held by friction wherever it is (the tip)
        out = []
        for i in range(4):
            if i < 2 and self.pins[i] is not None:
                out.append(tuple(self.pins[i][2]))
            else:
                out.append(self.tip(i))
        return out

    def observe(self):
        angles, speeds = [], []
        for upper, lower, _ in self.limbs:
            for a, b in ((self.torso, upper), (upper, lower)):
                angles.append(b.angle - a.angle)
                speeds.append(b.angular_velocity - a.angular_velocity)
        mass = sum(p.mass for p in self.parts)
        com = tuple(sum(p.mass * p.position[k] for p in self.parts) / mass for k in (0, 1))
        return {
            "t": self.t,
            "torso": (self.torso.position.x, self.torso.position.y, self.torso.angle),
            "torso_vel": (self.torso.velocity.x, self.torso.velocity.y, self.torso.angular_velocity),
            "angles": angles, "speeds": speeds,
            "tips": [self.tip(i) for i in range(4)],
            "tip_speeds": [self.tip_speed(i) for i in range(4)],
            "contacts": self.contacts(),
            "placed": self.placed(),
            "anchors": self.anchors(),
            "loads": self.hand_force + self.foot_force[2:],
            "cooling": [self.t < u for u in self.cool_until],
            "com": com, "work": self.work,
            "breaks": sum(1 for e in self.events if e[2] == "break"),
        }

    # -- drawing helpers ----------------------------------------------------------------------------
    def segments(self):
        return [(tuple(b.local_to_world((0, -self.half[b]))), tuple(b.local_to_world((0, self.half[b]))))
                for b in self.parts]

    def head(self):
        r = self.config["body"]["head_radius"]
        return tuple(self.torso.local_to_world((0, self.half[self.torso] + r))), r

    def roots(self):
        # shoulder and hip points, for drawing the torso cross-bars
        pose = (self.torso.position.x, self.torso.position.y, self.torso.angle)
        return [limb_root(pose, s) for s in self.specs]

    def mass(self):
        return sum(p.mass for p in self.parts)

