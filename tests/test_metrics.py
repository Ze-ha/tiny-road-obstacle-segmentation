"""I use the small example from slide 9 to check the hit and IoU rules."""

import unittest
from collections import Counter

import numpy as np

from evaluation.metrics import measure, regions, summary
from evaluation.threshold import calibrate
from visualization.tables import read, TABLES


class MetricTests(unittest.TestCase):
    def test_half_is_a_hit(self):
        """Check the exact 50% boundary and exclude ignored pixels."""
        mask = np.zeros((5, 7), dtype=np.uint8)
        mask[:, :4] = 2
        mask[:, 5] = 255
        pred = np.zeros_like(mask, dtype=bool)
        pred[:, 2:6] = True
        row = summary(measure(pred, mask))
        self.assertEqual((row["tiny_hits"], row["tp"], row["fp"], row["fn"]), (1, 10, 5, 10))
        self.assertEqual(row["valid"], 30)
        self.assertEqual(row["iou"], .4)
        pred[0, 2] = False
        self.assertEqual(summary(measure(pred, mask))["tiny_hits"], 0)

    def test_regions_in_readme(self):
        mask = np.array([
            [2, 2, 0, 0, 0, 0],
            [0, 2, 0, 0, 0, 0],
            [0, 0, 2, 0, 0, 2],
            [0, 0, 0, 0, 2, 2],
        ])
        _, _, areas = regions(mask)
        self.assertEqual(areas.tolist(), [4, 3])

        prediction = np.zeros_like(mask, dtype=bool)
        prediction[0, :2] = True
        prediction[2, 5] = True
        row = summary(measure(prediction, mask))
        self.assertEqual(row["tiny_hits"], 1)
        self.assertEqual(row["tiny_recall"], 0.5)

        # One extra GT pixel now connects A to B through a corner.
        mask[2, 3] = 2
        _, _, areas = regions(mask)
        self.assertEqual(areas.tolist(), [8])

    def test_area_boundaries(self):
        counts = Counter()
        for pixels in [1, 31, 32, 63, 64, 255, 256, 1023, 1024]:
            mask = np.full((1, pixels), 2)
            counts.update(measure(mask == 2, mask))
        self.assertEqual(summary(counts)["tiny_hits"], 6)
        self.assertEqual((counts["hit_256_1023"], counts["hit_1024plus"]), (2, 1))

    def test_diagonal_and_missing_depth(self):
        mask = np.diag([2, 2])
        counts = measure(mask == 2, mask, np.zeros_like(mask))
        self.assertEqual(counts["hit_unknown"], 1)

    def test_calibration_uses_background_and_strict_cut(self):
        """Check how ties at the cutoff affect the false-positive budget."""
        mask = np.zeros(20001, dtype=np.uint8)
        mask[:2] = [2, 255]
        score = np.zeros(mask.shape)
        score[:5] = [9, 10, 8, 7, 7]
        cut = calibrate([(score, mask)], 50)
        self.assertEqual(cut, 7)
        self.assertEqual(int(((score > cut) & (mask < 2)).sum()), 1)

    def test_recorded_tables(self):
        clear = read(TABLES / "clear.csv")
        weather = read(TABLES / "medium.csv")
        self.assertEqual((len(clear), len(weather)), (20, 16))
        for row in weather:
            for view in ("Original", "Rain", "Fog", "Snow", "Low light"):
                hits, fp = row[view].split(" / ")
                self.assertTrue(0 <= int(hits) <= 942 and float(fp) >= 0)
        self.assertEqual(len(read(TABLES / "resolution.csv")), 12)
        self.assertEqual(len(read(TABLES / "weather.csv")), 26)
