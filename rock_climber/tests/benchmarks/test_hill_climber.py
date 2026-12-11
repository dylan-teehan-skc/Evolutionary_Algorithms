import unittest

from benchmarks.baselines.hill_climber import hill_climber

SETTINGS = {"population_size": 10, "max_evaluations": 45, "mutation_prob": 0.15, "mutation_sigma": 0.1}


def sphere(g):
    return -sum((x - 0.7) ** 2 for x in g)


class HillClimberTest(unittest.TestCase):
    def test_spends_exactly_the_budget_and_never_evaluates_a_copy_of_its_parent(self):
        seen = []
        result = hill_climber(lambda g: seen.append(tuple(g)) or sphere(g), 5, SETTINGS, seed=1)
        self.assertEqual(len(seen), 45)
        self.assertEqual(result["evaluations"], 45)
        self.assertEqual([h["evaluations"] for h in result["history"]], [10, 20, 30, 40, 45])
        self.assertTrue(all(a != b for a, b in zip(seen, seen[1:])))

    def test_score_never_gets_worse_and_matches_its_genome(self):
        result = hill_climber(sphere, 5, dict(SETTINGS, max_evaluations=500), seed=2)
        bests = [h["best_score"] for h in result["history"]]
        self.assertEqual(bests, sorted(bests))
        self.assertEqual(sphere(result["best_genome"]), result["best_score"])

    def test_climbs_a_smooth_hill(self):
        start = hill_climber(sphere, 5, dict(SETTINGS, max_evaluations=10), seed=3)["best_score"]
        end = hill_climber(sphere, 5, dict(SETTINGS, max_evaluations=2000), seed=3)["best_score"]
        self.assertGreater(end, start)
        self.assertGreater(end, -0.01)

    def test_same_seed_same_run(self):
        self.assertEqual(hill_climber(sphere, 5, SETTINGS, 4), hill_climber(sphere, 5, SETTINGS, 4))


if __name__ == "__main__":
    unittest.main()
