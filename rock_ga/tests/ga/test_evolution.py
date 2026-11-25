import random
import unittest

from src.ga.evolution import blend, diversity, evolve, evolve_islands, initialise, migrate, mutate, random_search, tournament

SETTINGS = {"population_size": 10, "elites": 2, "max_evaluations": 50,
            "mutation_prob": 0.2, "mutation_sigma": 0.1, "tournament_size": 3}


def sphere(g):
    return -sum((x - 0.7) ** 2 for x in g)


class Counter:
    def __init__(self):
        self.calls, self.seen = 0, []

    def __call__(self, g):
        self.calls += 1
        self.seen.append(tuple(g))
        return sphere(g)


class EarlyStopTest(unittest.TestCase):
    def test_stops_after_patience_generations_without_improvement(self):
        flat = dict(SETTINGS, max_evaluations=10_000, patience=5)
        result = evolve(lambda g: 1.0, 4, flat, seed=1)
        self.assertEqual(len(result["history"]), 1 + 5)  # generation 0, then 5 that never beat it
        self.assertLess(result["evaluations"], 10_000)

    def test_an_improvement_resets_the_count(self):
        steps = iter(range(10_000))
        rising_then_flat = lambda g: min(next(steps), 25)  # every new genome scores higher until 25
        result = evolve(rising_then_flat, 4, dict(SETTINGS, max_evaluations=10_000, patience=3), seed=1)
        best = [h["best_score"] for h in result["history"]]
        self.assertEqual(best[-4:], [25] * 4)  # stopped 3 generations after the last improvement
        self.assertEqual(best.index(25), len(best) - 4)

    def test_a_stop_request_ends_the_run_after_the_current_generation_keeping_the_best(self):
        seen = []
        result = evolve(sphere, 4, dict(SETTINGS, max_evaluations=10_000), seed=1,
                        on_generation=seen.append, stop=lambda: len(seen) >= 3)
        self.assertEqual(len(result["history"]), 3)
        self.assertEqual(result["best_score"], max(h["best_score"] for h in result["history"]))

    def test_no_patience_setting_runs_the_whole_budget(self):
        self.assertGreaterEqual(evolve(lambda g: 1.0, 4, SETTINGS, seed=1)["evaluations"], 50)


class OperatorTest(unittest.TestCase):
    def test_initialise_draws_genes_in_unit_interval(self):
        pop = initialise(random.Random(1), 20, 23)
        self.assertEqual(len(pop), 20)
        self.assertTrue(all(len(g) == 23 and all(0 <= x <= 1 for x in g) for g in pop))

    def test_tournament_returns_best_contestant_when_all_compete(self):
        pop = [[0.1], [0.9], [0.5]]
        self.assertEqual(tournament(random.Random(1), pop, [1.0, 3.0, 2.0], size=3, replace=False), [0.9])

    def test_blend_children_are_convex_combinations(self):
        a, b = [0.0, 0.2, 1.0], [1.0, 0.6, 0.0]
        for c in blend(random.Random(3), a, b):
            self.assertTrue(all(min(x, y) <= z <= max(x, y) for x, y, z in zip(a, b, c)))

    def test_mutation_clips_to_unit_interval(self):
        out = mutate(random.Random(2), [0.0, 1.0] * 50, prob=1.0, sigma=5.0)
        self.assertTrue(all(0 <= x <= 1 for x in out))
        self.assertNotEqual(out, [0.0, 1.0] * 50)


class EvolveTest(unittest.TestCase):
    def test_budget_counts_every_call_and_stops_at_max(self):
        f = Counter()
        result = evolve(f, 5, SETTINGS, seed=4)
        self.assertEqual(f.calls, 50)
        self.assertEqual(result["evaluations"], 50)

    def test_last_generation_may_be_partial_so_the_budget_is_spent_exactly(self):
        f = Counter()
        result = evolve(f, 5, dict(SETTINGS, max_evaluations=55), seed=4)
        self.assertEqual(f.calls, 55)

    def test_never_re_evaluates_a_scored_genome(self):
        f = Counter()
        evolve(f, 5, SETTINGS, seed=4)
        self.assertEqual(len(f.seen), len(set(f.seen)))

    def test_elites_survive_and_best_never_drops(self):
        history = evolve(Counter(), 5, SETTINGS, seed=4)["history"]
        scores = [h["best_score"] for h in history]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(history[-1]["evaluations"], 50)

    def test_result_reports_best_ever(self):
        r = evolve(Counter(), 5, SETTINGS, seed=4)
        self.assertEqual(r["best_score"], sphere(r["best_genome"]))
        self.assertEqual(r["best_score"], r["history"][-1]["best_score"])

    def test_same_seed_same_run(self):
        self.assertEqual(evolve(Counter(), 5, SETTINGS, seed=9), evolve(Counter(), 5, SETTINGS, seed=9))

    def test_ga_improves_on_its_first_generation(self):
        h = evolve(Counter(), 5, dict(SETTINGS, max_evaluations=400), seed=1)["history"]
        self.assertGreater(h[-1]["best_score"], h[0]["best_score"])


ISLANDS = dict(SETTINGS, max_evaluations=400)


class IslandTest(unittest.TestCase):
    def test_migration_sends_each_islands_best_over_the_worst_of_the_next_in_a_ring(self):
        pops = [[[0.1], [0.2]], [[0.3], [0.4]], [[0.5], [0.6]]]
        scores = [[1, 2], [5, 3], [0, 9]]
        new_pops, new_scores = migrate(pops, scores)
        self.assertEqual(new_pops, [[[0.6], [0.2]], [[0.3], [0.2]], [[0.3], [0.6]]])
        self.assertEqual(new_scores, [[9, 2], [5, 2], [5, 9]])
        self.assertEqual(pops[0], [[0.1], [0.2]])  # inputs untouched

    def test_same_seed_same_run(self):
        self.assertEqual(evolve_islands(sphere, 5, ISLANDS, seed=2), evolve_islands(sphere, 5, ISLANDS, seed=2))

    def test_reports_the_best_across_islands_and_never_loses_it(self):
        r = evolve_islands(Counter(), 5, ISLANDS, seed=2, islands=3, migrate_every=2)
        best = [h["best_score"] for h in r["history"]]
        self.assertEqual(best, sorted(best))
        self.assertEqual(r["best_score"], sphere(r["best_genome"]))
        self.assertTrue(all(h["best_score"] == max(h["island_best"]) for h in r["history"]))

    def test_islands_evolve_apart_until_the_first_migration(self):
        # with migration never reached, each island's run is exactly a separate GA on its own seeded RNG
        r = evolve_islands(sphere, 5, ISLANDS, seed=2, islands=2, migrate_every=10_000)
        self.assertEqual(len(r["history"][0]["island_best"]), 2)
        self.assertNotEqual(r["history"][-1]["island_best"][0], r["history"][-1]["island_best"][1])

    def test_every_island_starts_with_the_seed_genomes(self):
        champion = [0.7] * 5
        r = evolve_islands(sphere, 5, ISLANDS, seed=2, islands=3, seeds=[champion])
        self.assertEqual(r["history"][0]["island_best"], [0.0, 0.0, 0.0])

    def test_budget_and_stop_work_like_evolve(self):
        f = Counter()
        r = evolve_islands(f, 5, dict(SETTINGS, max_evaluations=100), seed=2, islands=2)
        self.assertGreaterEqual(f.calls, 100)
        self.assertLess(f.calls, 100 + 2 * SETTINGS["population_size"])  # stops after the generation that crosses it
        seen = []
        r = evolve_islands(sphere, 5, ISLANDS, seed=2, on_generation=seen.append, stop=lambda: len(seen) >= 2)
        self.assertEqual(len(r["history"]), 2)

    def test_diversity_is_the_mean_gene_distance_between_genomes(self):
        self.assertEqual(diversity([[0.0, 0.0], [0.0, 0.0]]), 0.0)
        self.assertAlmostEqual(diversity([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), (1 + 1 + 2 ** 0.5) / 3)


class RandomSearchTest(unittest.TestCase):
    def test_a_batch_mapper_gives_the_same_run(self):
        def batch(f, gs):
            return [f(g) for g in list(gs)]  # stands in for a process pool's map
        self.assertEqual(evolve(sphere, 5, SETTINGS, seed=3), evolve(sphere, 5, SETTINGS, seed=3, mapper=batch))

    def test_seed_genomes_join_the_first_generation(self):
        champion = [0.7] * 5
        result = evolve(sphere, 5, SETTINGS, seed=3, seeds=[champion])
        self.assertEqual(result["history"][0]["best_genome"], champion)
        self.assertEqual(result["history"][0]["best_score"], 0.0)

    def test_same_budget_and_result_shape(self):
        f = Counter()
        r = random_search(f, 5, SETTINGS, seed=4)
        self.assertEqual(f.calls, 50)
        self.assertEqual(set(r), set(evolve(Counter(), 5, SETTINGS, seed=4)))
        self.assertEqual(len(r["history"]), 6)


if __name__ == "__main__":
    unittest.main()
