"""Analytical checks for evaluation units, directionality and voxel weighting."""
import unittest
import tempfile
from pathlib import Path

import numpy as np

from evaluate_mapping import VoxelAccumulator, evaluate_cloud, read_mapping_ply
from sonarsweep_mapping import write_ply


class MapEvaluationTests(unittest.TestCase):
    def test_saved_map_reader_preserves_exact_points_and_colors(self):
        xyz = np.array([[.01, 2., -3.], [.01, 2., -3.]], np.float32)
        rgb = np.array([[0, 10, 255], [255, 30, 0]], np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'map.ply'
            write_ply(path, xyz, rgb)
            actual_xyz, actual_rgb = read_mapping_ply(path)
            np.testing.assert_array_equal(actual_xyz, xyz)
            np.testing.assert_array_equal(actual_rgb, rgb)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                read_mapping_ply(path)

    def test_known_translation_uses_unsquared_metres(self):
        reference = np.array([[0., 0., 0.], [2., 0., 0.]])
        predicted = reference + [0., .1, 0.]
        metrics, forward, reverse = evaluate_cloud(predicted, reference, [.05, .2])
        np.testing.assert_allclose(forward, .1)
        np.testing.assert_allclose(reverse, .1)
        self.assertAlmostEqual(metrics['chamfer_l1_mean_m'], .1)
        self.assertEqual(metrics['thresholds'][0]['fscore'], 0.)
        self.assertEqual(metrics['thresholds'][1]['fscore'], 1.)

    def test_missing_surface_reduces_recall_not_precision(self):
        reference = np.array([[0., 0., 0.], [2., 0., 0.]])
        metrics, _, _ = evaluate_cloud(reference[:1], reference, [.1])
        self.assertEqual(metrics['accuracy']['mean_m'], 0.)
        self.assertEqual(metrics['completeness']['mean_m'], 1.)
        threshold = metrics['thresholds'][0]
        self.assertEqual(threshold['precision'], 1.)
        self.assertEqual(threshold['recall'], .5)
        self.assertAlmostEqual(threshold['fscore'], 2/3)

    def test_empty_prediction_is_failure_not_perfect_match(self):
        metrics, _, reverse = evaluate_cloud(np.empty((0, 3)), np.zeros((1, 3)), [.1])
        self.assertEqual(metrics['status'], 'empty_prediction')
        self.assertIsNone(metrics['accuracy']['mean_m'])
        self.assertEqual(metrics['thresholds'][0]['fscore'], 0.)
        self.assertTrue(np.isinf(reverse).all())
        with self.assertRaises(ValueError):
            evaluate_cloud(np.zeros((1, 3)), np.empty((0, 3)), [.1])

    def test_voxel_average_is_point_weighted_across_flushes(self):
        acc = VoxelAccumulator(.1, batch_frames=1)
        acc.add(np.array([[.01, 0., 0.], [.02, 0., 0.]]),
                np.array([[100, 0, 0], [200, 0, 0]], np.uint8))
        acc.add(np.array([[.03, 0., 0.], [-.01, 0., 0.]]),
                np.array([[0, 0, 0], [0, 255, 0]], np.uint8))
        xyz, rgb = acc.finish()
        self.assertEqual(len(xyz), 2)
        np.testing.assert_allclose(xyz[1], [.02, 0., 0.], atol=1e-8)
        np.testing.assert_array_equal(rgb[1], [100, 0, 0])
        self.assertEqual(acc.input_points, 4)


if __name__ == '__main__':
    unittest.main()
