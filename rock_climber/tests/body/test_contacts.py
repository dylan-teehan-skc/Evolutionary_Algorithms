import unittest

from src.body.contacts import ContactRules, can_grip, foot_pushes, hand_breaks
from src.walls.routes import Hold

RULES = ContactRules(grip_distance_m=0.04, grip_max_speed_m_per_s=1.0, overload_substeps_to_break=6,
                     overload_substeps_to_break_catch=24, catch_window_seconds=0.1, max_slip_m=0.03,
                     regrip_delay_seconds=0.3, foot_friction=1.0, foot_min_upward_push=0.5)
JUG = Hold("a", 0.0, 0.0, 0.05, "jug", 400.0)
FOOT_CHIP = Hold("b", 0.0, 0.0, 0.05, "foot", 150.0)


class GripTest(unittest.TestCase):
    def test_a_slow_hand_inside_the_patch_grips(self):
        self.assertTrue(can_grip((0.08, 0.0), 0.5, JUG, RULES, is_cooling_down=False))

    def test_no_grip_when_too_far_too_fast_cooling_down_or_on_a_foot_chip(self):
        self.assertFalse(can_grip((0.10, 0.0), 0.5, JUG, RULES, is_cooling_down=False))
        self.assertFalse(can_grip((0.0, 0.0), 1.5, JUG, RULES, is_cooling_down=False))
        self.assertFalse(can_grip((0.0, 0.0), 0.5, JUG, RULES, is_cooling_down=True))
        self.assertFalse(can_grip((0.0, 0.0), 0.5, FOOT_CHIP, RULES, is_cooling_down=False))


class BreakTest(unittest.TestCase):
    def test_a_fresh_catch_survives_an_overload_that_breaks_an_old_grip(self):
        self.assertTrue(hand_breaks(6, 0.0, RULES))
        self.assertFalse(hand_breaks(6, 0.0, RULES, is_fresh_catch=True))
        self.assertTrue(hand_breaks(24, 0.0, RULES, is_fresh_catch=True))

    def test_a_hand_pulled_off_its_pin_breaks(self):
        self.assertTrue(hand_breaks(0, 0.04, RULES, is_fresh_catch=True))


class FootTest(unittest.TestCase):
    def test_a_ledge_only_supports_a_mostly_upward_push(self):
        self.assertTrue(foot_pushes(0.9, RULES.foot_min_upward_push))
        self.assertFalse(foot_pushes(0.2, RULES.foot_min_upward_push))


if __name__ == "__main__":
    unittest.main()
