import unittest

from src.scoring.fitness import finish_grip, partial, quality, score, verified

CPS = [(0.0, 1.5, 0.25), (0.0, 2.0, 0.25)]
CFG = {"hold_seconds": 0.25, "max_speed": 0.3, "work_ref": 400.0, "break_ref": 3}
HELD = ("a", "b", "c", "d")
DT = 1 / 60


def frames(path, placed=HELD, speed=0.0):
    # path: list of (seconds, (x, y)) segments held at that point
    out, t = [], 0.0
    for secs, xy in path:
        for _ in range(round(secs / DT)):
            out.append({"t": t, "torso": xy, "speed": speed, "placed": placed})
            t += DT
    return out


def run(trace, end="time", work=0.0, breaks=0, seconds=10.0):
    return {"trace": trace, "end": end, "work": work, "breaks": breaks, "seconds": seconds}


class VerifiedTest(unittest.TestCase):
    def test_checkpoint_needs_a_held_window(self):
        self.assertEqual(verified(frames([(1.0, (0, 1.2)), (0.2, (0, 1.5))]), CPS, CFG), [])
        self.assertEqual(len(verified(frames([(1.0, (0, 1.2)), (0.3, (0, 1.5))]), CPS, CFG)), 1)

    def test_checkpoints_count_in_order_only(self):
        self.assertEqual(verified(frames([(0.5, (0, 2.0)), (0.5, (0, 1.2))]), CPS, CFG), [])

    def test_too_fast_or_unsupported_does_not_count(self):
        self.assertEqual(verified(frames([(0.5, (0, 1.5))], speed=0.5), CPS, CFG), [])
        one_hand = ("a", None, None, "d")
        self.assertEqual(len(verified(frames([(0.5, (0, 1.5))], placed=one_hand), CPS, CFG)), 1)
        no_hand = (None, None, "c", "d")
        self.assertEqual(verified(frames([(0.5, (0, 1.5))], placed=no_hand), CPS, CFG), [])
        one_contact = ("a", None, None, None)
        self.assertEqual(verified(frames([(0.5, (0, 1.5))], placed=one_contact), CPS, CFG), [])


class FinishTest(unittest.TestCase):
    def test_finish_requires_a_sustained_grip_from_one_hand(self):
        since = [None, None]
        for t, placed in enumerate([(None, None, "F"), ("F", None), (None, "F")]):
            self.assertFalse(finish_grip(since, {"t": t, "placed": placed}, "F", 1))
        self.assertTrue(finish_grip(since, {"t": 3, "placed": (None, "F")}, "F", 1))

    def test_top_grip_earns_two_points_beyond_the_dyno(self):
        climb = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]))
        dyno = dict(climb, finish={"time": 4})
        top = dict(climb, finish={"time": 4, "top_time": 8})
        self.assertGreater(score(top, CPS, CFG) - score(dyno, CPS, CFG), 2.0 - 0.19)  # minus at most the speed share

    def test_finish_beats_the_best_near_miss(self):
        climb = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]))
        miss = dict(climb, finish={"time": None, "closest": 0})
        caught = dict(climb, finish={"time": 9, "closest": 0}, work=400, breaks=3)
        self.assertGreater(score(caught, CPS, CFG), score(miss, CPS, CFG))
        self.assertLess(score(miss, CPS, CFG), 2.35 + 0.5)  # + at most the speed credit


class JumpsTest(unittest.TestCase):
    CLIMB = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]))

    def jumps(self, catches, **more):
        return dict(self.CLIMB, finish={"time": catches[0] if catches else None, "catches": catches, "jumps": 3,
                                        "closest": None, **more})

    def test_each_jump_caught_is_worth_one_point(self):
        one, two = score(self.jumps([4.0]), CPS, CFG), score(self.jumps([4.0, 9.0]), CPS, CFG)
        self.assertGreater(two - one, 1.0 - 0.19)  # a later finish costs at most the speed share of quality

    def test_pressing_finish_is_worth_two_more(self):
        done, pressed = self.jumps([4.0, 6.0, 8.0]), self.jumps([4.0, 6.0, 8.0], top_time=9.0)
        self.assertGreater(score(pressed, CPS, CFG) - score(done, CPS, CFG), 1.99)

    def test_a_near_miss_on_the_next_jump_is_worth_less_than_catching_it(self):
        miss, caught = self.jumps([4.0], closest=0.0), self.jumps([4.0, 9.0])
        self.assertGreater(score(miss, CPS, CFG), score(self.jumps([4.0]), CPS, CFG))
        self.assertGreater(score(caught, CPS, CFG), score(miss, CPS, CFG))


class SpeedTest(unittest.TestCase):
    # each verified checkpoint earns a little for being early: a faster climb of the same route always scores higher,
    # all the speed credit together stays under half a point, and reaching one more checkpoint never costs any
    def test_the_same_climb_done_faster_scores_higher(self):
        # the climb reaches only the first checkpoint (the case quality's finish-time share never sees)
        slow = run(frames([(4.0, (0, 1.0)), (0.3, (0, 1.5)), (1.0, (0, 1.6))]), seconds=20.0)
        fast = run(frames([(0.5, (0, 1.0)), (0.3, (0, 1.5)), (4.5, (0, 1.6))]), seconds=20.0)
        self.assertEqual(len(verified(slow["trace"], CPS, CFG)), len(verified(fast["trace"], CPS, CFG)))
        self.assertGreater(score(fast, CPS, CFG), score(slow, CPS, CFG))

    def test_all_speed_credit_is_under_half_a_point(self):
        instant = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]), seconds=1e6)
        never = run(frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))]), seconds=0.6)
        self.assertLess(score(instant, CPS, CFG) - score(never, CPS, CFG), 0.5 + 0.19)  # speed + quality's own share

    def test_one_more_checkpoint_late_still_beats_stopping_early_and_fast(self):
        one = run(frames([(0.3, (0, 1.5)), (5.0, (0, 1.6))]), seconds=10.0)
        two_late = run(frames([(0.3, (0, 1.5)), (9.0, (0, 1.6)), (0.3, (0, 2.0))]), seconds=10.0)
        self.assertGreater(score(two_late, CPS, CFG), score(one, CPS, CFG) + 0.5)


class PartialTest(unittest.TestCase):
    def test_partial_is_the_best_supported_approach(self):
        start = (0.0, 1.0)  # 0.5 from the first checkpoint
        tr = frames([(0.5, start), (0.1, (0, 1.25)), (0.1, (0, 1.1))])
        self.assertAlmostEqual(partial(tr, CPS, [], start), 0.5)

    def test_partial_ignores_unsupported_frames(self):
        start = (0.0, 1.0)
        tr = frames([(0.5, start)]) + frames([(0.1, (0, 1.4))], placed=(None, None, "c", "d"))
        self.assertAlmostEqual(partial(tr, CPS, [], start), 0.0)

    def test_finished_route_has_no_partial(self):
        tr = frames([(0.3, (0, 1.5)), (0.3, (0, 2.0))])
        self.assertEqual(partial(tr, CPS, verified(tr, CPS, CFG), (0, 1.0)), 0.0)


class ScoreTest(unittest.TestCase):
    def test_another_checkpoint_always_beats_quality(self):
        one = run(frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))]))
        best_quality = score(one, CPS, CFG)
        self.assertLess(best_quality, 2.0)
        self.assertGreaterEqual(best_quality, 1.0)

    def test_fall_keeps_progress_but_loses_quality(self):
        tr = frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))])
        self.assertEqual(quality(run(tr, end="fall"), CPS, CFG, verified(tr, CPS, CFG)), 0.0)
        self.assertGreaterEqual(score(run(tr, end="fall"), CPS, CFG), 1.0)

    def test_no_progress_scores_no_quality(self):
        tr = frames([(1.0, (0, 1.0))])
        self.assertEqual(score(run(tr), CPS, CFG), 0.0)

    def test_less_work_and_fewer_breaks_score_higher(self):
        tr = frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))])
        self.assertGreater(score(run(tr, work=50), CPS, CFG), score(run(tr, work=300), CPS, CFG))
        self.assertGreater(score(run(tr, breaks=0), CPS, CFG), score(run(tr, breaks=2), CPS, CFG))

    def test_faster_finish_scores_higher(self):
        quick = frames([(0.3, (0, 1.0)), (0.3, (0, 1.5)), (0.3, (0, 2.0))])
        slow = frames([(3.0, (0, 1.0)), (0.3, (0, 1.5)), (0.3, (0, 2.0))])
        self.assertGreater(score(run(quick), CPS, CFG), score(run(slow), CPS, CFG))
        self.assertGreaterEqual(score(run(quick), CPS, CFG), 2.0)

    def test_non_finite_scores_zero(self):
        tr = frames([(0.5, (0, 1.0)), (0.3, (0, 1.5))])
        self.assertEqual(score(run(tr, end="non_finite"), CPS, CFG), 0.0)


if __name__ == "__main__":
    unittest.main()

