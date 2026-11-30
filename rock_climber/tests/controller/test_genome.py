import unittest

from src.controller.genome import GENES, MOVE_WEIGHT_NAMES, decode


class GenomeTest(unittest.TestCase):
    def test_the_genome_has_36_genes_with_unique_names_and_meanings(self):
        self.assertEqual(len(GENES), 36)
        self.assertEqual(len({gene.name for gene in GENES}), 36)
        self.assertTrue(all(gene.meaning for gene in GENES))

    def test_genes_map_linearly_onto_their_ranges(self):
        style = decode([0.0] * 36)
        self.assertEqual((style.arm_stiffness, style.prepare_shift_m, style.right_side_bias), (1.0, -0.15, -1.0))
        style = decode([1.0] * 36)
        self.assertEqual((style.arm_stiffness, style.reach_timeout_seconds, style.right_side_bias), (20.0, 1.5, 1.0))

    def test_move_weights_are_shares_of_one(self):
        style = decode([0.2, 0.6, 0.2, 0.0, 0.0, 0.0] + [0.5] * 30)
        self.assertAlmostEqual(sum(getattr(style, name) for name in MOVE_WEIGHT_NAMES), 1.0)
        self.assertAlmostEqual(style.reach_distance_penalty, 0.6)

    def test_all_zero_move_weights_fall_back_to_uniform(self):
        style = decode([0.0] * 36)
        self.assertTrue(all(abs(getattr(style, name) - 1 / 6) < 1e-12 for name in MOVE_WEIGHT_NAMES))

    def test_wrong_length_is_rejected(self):
        with self.assertRaises(ValueError):
            decode([0.5] * 35)


if __name__ == "__main__":
    unittest.main()
