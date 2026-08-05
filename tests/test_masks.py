import unittest

import numpy as np

from scail_pipeline.masks import compose_roles, mask_statistics, palette_labels


class MaskTests(unittest.TestCase):
    def test_two_role_palette_and_score_wins_overlap(self):
        a = np.array([[1, 1], [0, 0]], dtype=bool)
        b = np.array([[0, 1], [0, 1]], dtype=bool)

        rgb = compose_roles({"a": a, "b": b}, {"a": 0.7, "b": 0.9}, "two")

        np.testing.assert_array_equal(rgb[0, 0], [255, 0, 0])
        np.testing.assert_array_equal(rgb[0, 1], [0, 255, 0])
        np.testing.assert_array_equal(rgb[1, 1], [0, 255, 0])
        np.testing.assert_array_equal(rgb[1, 0], [0, 0, 0])

    def test_overlap_tie_favors_first_role(self):
        mask = np.ones((1, 1), dtype=bool)
        rgb = compose_roles({"a": mask, "b": mask}, {"a": 0.5, "b": 0.5}, "two")
        np.testing.assert_array_equal(rgb[0, 0], [255, 0, 0])

    def test_single_role_is_white(self):
        mask = np.array([[False, True]], dtype=bool)
        rgb = compose_roles({"subject": mask}, {"subject": 1.0}, "single")
        np.testing.assert_array_equal(rgb.tolist(), [[[0, 0, 0], [255, 255, 255]]])

    def test_palette_labels_use_scail_threshold(self):
        rgb = np.array([[[224, 0, 0], [225, 0, 0], [255, 255, 0]]], dtype=np.uint8)
        labels = palette_labels(rgb)
        self.assertEqual(labels.tolist(), [[0, 2, 5]])

    def test_mask_statistics_reports_role_area_and_centroid(self):
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        rgb[1:3, 1:3] = (255, 0, 0)
        stats = mask_statistics(rgb, "two")
        self.assertEqual(stats["a"]["area"], 4)
        self.assertEqual(stats["a"]["centroid"], [1.5, 1.5])
        self.assertFalse(stats["a"]["touches_boundary"])


if __name__ == "__main__":
    unittest.main()
