import unittest

from src.scoring.fitness import climb_quality, finish_grip, partial_progress, score, verified_checkpoint_times

CHECKPOINTS = [(0.0, 1.5, 0.25), (0.0, 2.0, 0.25)]
CONFIG = {"checkpoint_hold_seconds": 0.25, "checkpoint_max_speed_m_per_s": 0.3, "work_for_no_credit_j": 400.0, "breaks_for_no_credit": 3}
HELD = ("a", "b", "c", "d")
DT = 1 / 60


def frames(stays, placed=HELD, speed=0.0):
    """A trace whose torso stays at each (x, y) for the given seconds, in turn."""
    trace, t = [], 0.0
    for seconds, position in stays:
        for _ in range(round(seconds / DT)):
            trace.append({"t": t, "torso": position, "speed": speed, "placed": placed})
            t += DT
    return trace


def jumps(catches=(), **change):
    record = {"catches": list(catches), "jumps": 3, "closest": None, "top_time": None, "supported_rise_after_catch": 0.0}
    return dict(record, **change)


def run(trace, end="time", work=0.0, breaks=0, seconds=10.0, finish=None):
    return {"trace": trace, "end": end, "work": work, "breaks": breaks, "seconds": seconds,
            "finish": finish or jumps()}


class VerifiedTest(unittest.TestCase):
    def test_checkpoint_needs_a_held_window(self):
        self.assertEqual(verified_checkpoint_times(frames([(1.0, (0, 1.2)), (0.2, (0, 1.5))]), CHECKPOINTS, CONFIG), [])
        self.assertEqual(len(verified_checkpoint_times(frames([(1.0, (0, 1.2)), (0.3, (0, 1.5))]), CHECKPOINTS, CONFIG)), 1)

    def test_checkpoints_count_in_order_only(self):
        self.assertEqual(verified_checkpoint_times(frames([(0.5, (0, 2.0)), (0.5, (0, 1.2))]), CHECKPOINTS, CONFIG), [])

    def test_too_fast_or_unsupported_does_not_count(self):
        self.assertEqual(verified_checkpoint_times(frames([(0.5, (0, 1.5))], speed=0.5), CHECKPOINTS, CONFIG), [])
        one_hand = ("a", None, None, "d")
        self.assertEqual(len(verified_checkpoint_times(frames([(0.5, (0, 1.5))], placed=one_hand), CHECKPOINTS, CONFIG)), 1)
        no_hand = (None, None, "c", "d")
        self.assertEqual(verified_checkpoint_times(frames([(0.5, (0, 1.5))], placed=no_hand), CHECKPOINTS, CONFIG), [])
        one_contact = ("a", None, None, None)
        self.assertEqual(verified_checkpoint_times(frames([(0.5, (0, 1.5))], placed=one_contact), CHECKPOINTS, CONFIG), [])


class FinishTest(unittest.TestCase):
    def test_finish_requires_a_sustained_grip_from_one_hand(self):
        since = [None, None]
        for t, placed in enumerate([(None, None, "F"), ("F", None), (None, "F")]):
            self.assertFalse(finish_grip(since, {"t": t, "placed": placed}, "F", 1))
        self.assertTrue(finish_grip(since, {"t": 3, "placed": (None, "F")}, "F", 1))

    def test_top_grip_earns_two_points_beyond_the_dyno(self):
        climb = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]))
        dyno = dict(climb, finish=jumps([4]))
        top = dict(climb, finish=jumps([4], top_time=8))
        self.assertGreater(score(top, CHECKPOINTS, CONFIG) - score(dyno, CHECKPOINTS, CONFIG), 2.0 - 0.19)

    def test_finish_beats_the_best_near_miss(self):
        climb = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]))
        miss = dict(climb, finish=jumps(closest=0))
        caught = dict(climb, finish=jumps([9], closest=0), work=400, breaks=3)
        self.assertGreater(score(caught, CHECKPOINTS, CONFIG), score(miss, CHECKPOINTS, CONFIG))
        self.assertLess(score(miss, CHECKPOINTS, CONFIG), 2.35 + 0.5)


class JumpsTest(unittest.TestCase):
    CLIMB = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]))

    def jumps(self, catches, **more):
        return dict(self.CLIMB, finish=jumps(catches, **more))

    def test_each_jump_caught_is_worth_one_point(self):
        one, two = score(self.jumps([4.0]), CHECKPOINTS, CONFIG), score(self.jumps([4.0, 9.0]), CHECKPOINTS, CONFIG)
        self.assertGreater(two - one, 1.0 - 0.19)

    def test_pressing_finish_is_worth_two_more(self):
        done, pressed = self.jumps([4.0, 6.0, 8.0]), self.jumps([4.0, 6.0, 8.0], top_time=9.0)
        self.assertGreater(score(pressed, CHECKPOINTS, CONFIG) - score(done, CHECKPOINTS, CONFIG), 1.99)

    def test_a_near_miss_on_the_next_jump_is_worth_less_than_catching_it(self):
        miss, caught = self.jumps([4.0], closest=0.0), self.jumps([4.0, 9.0])
        self.assertGreater(score(miss, CHECKPOINTS, CONFIG), score(self.jumps([4.0]), CHECKPOINTS, CONFIG))
        self.assertGreater(score(caught, CHECKPOINTS, CONFIG), score(miss, CHECKPOINTS, CONFIG))


class SpeedTest(unittest.TestCase):
    # each verified checkpoint earns a little for being early: a faster climb of the same route always scores higher,
    # all the speed credit together stays under half a point, and reaching one more checkpoint never costs any
    def test_the_same_climb_done_faster_scores_higher(self):
        # the climb reaches only the first checkpoint (the case quality's finish-time share never sees)
        slow = run(frames([(4.0, (0, 1.0)), (0.3, (0, 1.5)), (1.0, (0, 1.6))]), seconds=20.0)
        fast = run(frames([(0.5, (0, 1.0)), (0.3, (0, 1.5)), (4.5, (0, 1.6))]), seconds=20.0)
        self.assertEqual(len(verified_checkpoint_times(slow["trace"], CHECKPOINTS, CONFIG)), len(verified_checkpoint_times(fast["trace"], CHECKPOINTS, CONFIG)))
        self.assertGreater(score(fast, CHECKPOINTS, CONFIG), score(slow, CHECKPOINTS, CONFIG))

    def test_all_speed_credit_is_under_half_a_point(self):
        instant = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]), seconds=1e6)
        never = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]), seconds=0.6)
        self.assertLess(score(instant, CHECKPOINTS, CONFIG) - score(never, CHECKPOINTS, CONFIG), 0.5 + 0.19)

    def test_one_more_checkpoint_late_still_beats_stopping_early_and_fast(self):
        one = run(frames([(0.3, (0, 1.5)), (5.0, (0, 1.6))]), seconds=10.0)
        two_late = run(frames([(0.3, (0, 1.5)), (9.0, (0, 1.6)), (0.3, (0, 2.0))]), seconds=10.0)
        self.assertGreater(score(two_late, CHECKPOINTS, CONFIG), score(one, CHECKPOINTS, CONFIG) + 0.5)


class PartialTest(unittest.TestCase):
    def test_partial_is_the_best_supported_approach(self):
        start = (0.0, 1.0)
        trace = frames([(0.5, start), (0.1, (0, 1.25)), (0.1, (0, 1.1))])
        self.assertAlmostEqual(partial_progress(trace, CHECKPOINTS, [], start), 0.5)

    def test_partial_ignores_unsupported_frames(self):
        start = (0.0, 1.0)
        trace = frames([(0.5, start)]) + frames([(0.1, (0, 1.4))], placed=(None, None, "c", "d"))
        self.assertAlmostEqual(partial_progress(trace, CHECKPOINTS, [], start), 0.0)

    def test_finished_route_has_no_partial(self):
        trace = frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))])
        self.assertEqual(partial_progress(trace, CHECKPOINTS, verified_checkpoint_times(trace, CHECKPOINTS, CONFIG), (0, 1.0)), 0.0)


class ScoreTest(unittest.TestCase):
    def test_another_checkpoint_always_beats_quality(self):
        one = run(frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))]))
        best_quality = score(one, CHECKPOINTS, CONFIG)
        self.assertLess(best_quality, 2.0)
        self.assertGreaterEqual(best_quality, 1.0)

    def test_fall_keeps_progress_but_loses_quality(self):
        trace = frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))])
        self.assertEqual(climb_quality(run(trace, end="fall"), CONFIG, verified_checkpoint_times(trace, CHECKPOINTS, CONFIG)), 0.0)
        self.assertGreaterEqual(score(run(trace, end="fall"), CHECKPOINTS, CONFIG), 1.0)

    def test_no_progress_scores_no_quality(self):
        trace = frames([(1.0, (0, 1.0))])
        self.assertEqual(score(run(trace), CHECKPOINTS, CONFIG), 0.0)

    def test_less_work_and_fewer_breaks_score_higher(self):
        trace = frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))])
        self.assertGreater(score(run(trace, work=50), CHECKPOINTS, CONFIG), score(run(trace, work=300), CHECKPOINTS, CONFIG))
        self.assertGreater(score(run(trace, breaks=0), CHECKPOINTS, CONFIG), score(run(trace, breaks=2), CHECKPOINTS, CONFIG))

    def test_faster_finish_scores_higher(self):
        quick = frames([(0.3, (0, 1.0)), (0.3, (0, 1.5)), (0.3, (0, 2.0))])
        slow = frames([(3.0, (0, 1.0)), (0.3, (0, 1.5)), (0.3, (0, 2.0))])
        self.assertGreater(score(run(quick), CHECKPOINTS, CONFIG), score(run(slow), CHECKPOINTS, CONFIG))
        self.assertGreaterEqual(score(run(quick), CHECKPOINTS, CONFIG), 2.0)

    def test_non_finite_scores_zero(self):
        trace = frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))])
        self.assertEqual(score(run(trace, end="non_finite"), CHECKPOINTS, CONFIG), 0.0)


if __name__ == "__main__":
    unittest.main()

