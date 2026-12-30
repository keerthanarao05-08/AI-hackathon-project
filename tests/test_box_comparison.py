"""Synthetic geometry fixtures, not medical annotations."""
import json
import unittest

from medvision.box_comparison import box_iou, compare_boxes, parse_reference


class BoxComparisonTests(unittest.TestCase):
    def test_iou_geometry(self):
        size = (100, 100)
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10], size), 1)
        self.assertEqual(box_iou([0, 0, 10, 10], [10, 0, 20, 10], size), 0)
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30], size), 0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10], size), 1 / 3)

    def test_best_reference_and_empty_reference(self):
        prediction = {"label": "Fracture", "score": 0.7, "box": [0, 0, 10, 10]}
        refs = [{"label": "Fracture", "box": [20, 20, 30, 30]},
                {"label": "Fracture", "box": [0, 0, 10, 10]}]
        row = compare_boxes([prediction], refs, (100, 100))[0]
        self.assertEqual(row["Best reference"], 2)
        self.assertEqual(row["Best IoU"], 1)
        self.assertTrue(row["Overlaps reference"])
        row = compare_boxes([prediction], [], (100, 100))[0]
        self.assertIsNone(row["Best IoU"])
        self.assertFalse(row["Overlaps reference"])
        self.assertEqual(compare_boxes([], refs, (100, 100)), [])

    def test_reference_requires_matching_image_and_valid_boxes(self):
        fixture = {"coordinate_format": "xyxy_pixels", "image_sha256": "fixture",
                   "width": 100, "height": 100,
                   "boxes": [{"label": "Fracture", "box": [1, 2, 10, 20]}]}
        self.assertEqual(len(parse_reference(json.dumps(fixture).encode(), "fixture", (100, 100))), 1)
        with self.assertRaises(ValueError):
            parse_reference(json.dumps(fixture).encode(), "different", (100, 100))
        for bad in ([1, 2, 1, 20], [-1, 0, 4, 4], [0, 0, 101, 4], [0, 0, float("nan"), 4]):
            fixture["boxes"][0]["box"] = bad
            with self.assertRaises(ValueError):
                parse_reference(json.dumps(fixture).encode(), "fixture", (100, 100))
        fixture["boxes"][0] = {"label": "unknown", "box": [1, 2, 10, 20]}
        with self.assertRaises(ValueError):
            parse_reference(json.dumps(fixture).encode(), "fixture", (100, 100))


if __name__ == "__main__":
    unittest.main()
