import unittest

from benchmarks.baselines.random_search import random_search
from src.ga.runner import run

SETTINGS = {"population_size": 10, "max_evaluations": 45}


def sphere(g):
    return -sum((x - 0.7) ** 2 for x in g)


class RandomSearchTest(unittest.TestCase):
    def test_spends_exactly_the_budget(self):
        calls = []
        result = random_search(lambda g: calls.append(g) or 0.0, 3, SETTINGS, seed=1)
        self.assertEqual(len(calls), 45)
        self.assertEqual(result["evaluations"], 45)
        self.assertEqual([h["evaluations"] for h in result["history"]], [10, 20, 30, 40, 45])

    def test_best_never_gets_worse_and_is_the_best_seen(self):
        seen = []
        result = random_search(lambda g: seen.append(sphere(g)) or sphere(g), 5, SETTINGS, seed=2)
        bests = [h["best_score"] for h in result["history"]]
        self.assertEqual(bests, sorted(bests))
        self.assertEqual(result["best_score"], max(seen))
        self.assertEqual(sphere(result["best_genome"]), result["best_score"])

    def test_same_seed_same_run_different_seed_different_run(self):
        self.assertEqual(random_search(sphere, 5, SETTINGS, 3), random_search(sphere, 5, SETTINGS, 3))
        self.assertNotEqual(random_search(sphere, 5, SETTINGS, 3), random_search(sphere, 5, SETTINGS, 4))

    def test_runner_gives_the_same_run_on_a_pool(self):
        self.assertEqual(run(sphere, 5, SETTINGS, 3, search=random_search),
                         run(sphere, 5, SETTINGS, 3, workers=2, search=random_search))


if __name__ == "__main__":
    unittest.main()
