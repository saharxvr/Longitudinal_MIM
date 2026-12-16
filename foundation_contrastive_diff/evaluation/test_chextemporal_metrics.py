"""Hand-checkable checks for provisional gold-box grounding measurements."""

import json
import unittest

import numpy as np

from evaluation.chextemporal_metrics import grounding_metrics


class GroundingMetricTests(unittest.TestCase):
    def test_correct_and_inverted_localization_are_distinguished(self):
        mask = np.array([[True, True], [False, False]])
        scores = np.array([[.9, .8], [.2, .1]])
        result = grounding_metrics(scores, mask)
        self.assertEqual(result["pixel_auroc"], 1.)
        self.assertEqual(result["pointing_accuracy"], 1.)
        self.assertEqual(result["area_matched_iou"], 1.)
        self.assertAlmostEqual(result["energy_in_box"], .9375)
        self.assertAlmostEqual(result["cnr"], .7 / np.sqrt(.005))
        inverse = grounding_metrics(-scores, mask)
        self.assertEqual(inverse["pixel_auroc"], 0.)
        self.assertEqual(inverse["pointing_accuracy"], 0.)
        self.assertEqual(inverse["area_matched_iou"], 0.)
        self.assertLess(inverse["signed_contrast"], 0.)
        self.assertAlmostEqual(inverse["cnr"], result["cnr"])

    def test_constant_maps_get_chance_auroc_and_expose_undefined_metrics(self):
        mask = np.array([[True, False], [False, False]])
        result = grounding_metrics(np.zeros((2, 2)), mask)
        self.assertEqual(result["pixel_auroc"], .5)
        self.assertEqual(result["pointing_accuracy"], .25)
        self.assertEqual(result["random_pointing_baseline"], .25)
        self.assertTrue(result["constant_map"])
        self.assertTrue(result["area_cutoff_tied"])
        self.assertEqual(result["maximum_ties"], 4)
        self.assertIsNone(result["cnr"])
        self.assertIsNone(result["energy_in_box"])
        self.assertIn("cnr", result["undefined_metrics"])
        json.dumps(result, allow_nan=False)

    def test_auroc_matches_pairwise_comparison_with_ties(self):
        scores = np.array([[0., 1., 1.], [2., 2., 3.]])
        mask = np.array([[True, False, True], [False, True, False]])
        positive, negative = scores[mask], scores[~mask]
        expected = np.mean([
            float(p > n) + .5 * float(p == n) for p in positive for n in negative
        ])
        self.assertAlmostEqual(grounding_metrics(scores, mask)["pixel_auroc"], expected)

    def test_tied_area_cutoff_is_flagged_and_exactly_area_matched(self):
        scores = np.array([[3., 2.], [2., 0.]])
        mask = np.array([[True, False], [True, False]])
        result = grounding_metrics(scores, mask)
        self.assertTrue(result["area_cutoff_tied"])
        # Row-major tie handling selects (0,1), not the equally scored (1,0).
        self.assertAlmostEqual(result["area_matched_iou"], 1 / 3)

    def test_normalization_is_affine_invariant_without_mutating_inputs(self):
        scores = np.array([[4., 3.], [2., 1.]])
        mask = np.array([[True, False], [True, False]])
        before = scores.copy()
        first = grounding_metrics(scores, mask)
        second = grounding_metrics(7 * scores - 42, mask)
        for key in ("pixel_auroc", "pointing_accuracy", "area_matched_iou",
                    "cnr", "signed_contrast", "energy_in_box"):
            self.assertAlmostEqual(first[key], second[key])
        np.testing.assert_array_equal(scores, before)

    def test_rejects_bad_geometry_nonfinite_scores_and_invalid_masks(self):
        scores = np.ones((2, 2))
        valid = np.array([[True, False], [False, False]])
        for mask in (np.ones((2, 2), bool), np.zeros((2, 2), bool),
                     np.ones((2, 3), bool), valid.astype(float)):
            with self.assertRaises(ValueError):
                grounding_metrics(scores, mask)
        for invalid in (np.array([[np.nan, 0.], [0., 0.]]),
                        np.array([[np.inf, 0.], [0., 0.]]), scores.astype(complex),
                        np.array([["a", "b"], ["c", "d"]]), np.zeros((1, 2, 2))):
            with self.assertRaises(ValueError):
                grounding_metrics(invalid, valid)


if __name__ == "__main__":
    unittest.main()
