import unittest

from src.controller.genome import DEFAULTS, LAYOUT, SIZES, decode, extend

WEIGHTS = ("w_progress", "w_distance", "w_capacity", "w_support", "w_future", "w_revisit")


class GenomeTest(unittest.TestCase):
    def test_versions_have_the_reported_sizes_and_nest(self):
        self.assertEqual(SIZES, {1: 20, 2: 27, 3: 31, 4: 32, 5: 33, 6: 36})
        for v in range(2, max(LAYOUT) + 1):
            self.assertEqual(LAYOUT[v][:SIZES[v - 1]], LAYOUT[v - 1])  # each version only appends

    def test_genes_map_linearly_onto_their_bounds(self):
        p = decode([0.0] * 20)
        self.assertEqual((p["arm_kp"], p["shift"], p["lr_bias"]), (1.0, -0.15, -1.0))
        p = decode([1.0] * 20)
        self.assertEqual((p["arm_kp"], p["reach_time"], p["lr_bias"]), (20.0, 1.5, 1.0))

    def test_scoring_weights_are_shares_of_one(self):
        p = decode([0.2, 0.6, 0.2, 0.0, 0.0, 0.0] + [0.5] * 14)
        self.assertAlmostEqual(sum(p[w] for w in WEIGHTS), 1.0)
        self.assertAlmostEqual(p["w_distance"], 0.6)

    def test_all_zero_weights_fall_back_to_uniform(self):
        p = decode([0.0] * 20)
        self.assertTrue(all(abs(p[w] - 1 / 6) < 1e-12 for w in WEIGHTS))

    def test_v1_uses_fixed_values_for_later_genes(self):
        p = decode([0.5] * 20)
        for name, value in DEFAULTS.items():
            self.assertEqual(p[name], value)

    def test_every_fixed_value_is_reachable_by_its_later_gene(self):
        for name, value in DEFAULTS.items():
            lo, hi = next((lo, hi) for n, lo, hi in LAYOUT[max(LAYOUT)] if n == name)
            self.assertTrue(lo <= value <= hi, name)

    def test_extending_a_genome_keeps_its_behaviour(self):
        g = [0.3, 0.1, 0.9, 0.4, 0.2, 0.7] + [0.25] * 14
        for v in range(2, max(LAYOUT) + 1):
            got, want = decode(extend(g, v)), dict(decode(g), version=v)
            self.assertEqual(got.keys(), want.keys())
            for k in want:  # equal up to float round-off from the gene round trip
                self.assertAlmostEqual(got[k], want[k], places=12, msg=k)

    def test_wrong_length_is_rejected(self):
        with self.assertRaises(ValueError):
            decode([0.5] * 21)


if __name__ == "__main__":
    unittest.main()
