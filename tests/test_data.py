"""I check that the mask follows the road scene and the weather stays reproducible."""
import unittest
from importlib.util import find_spec

import numpy as np

from config import SEED, SOD
from data.dataset import SODDataset, labels
from data.prepare import check_split
from data.transforms import rotate, rotate_batch, transform
from data.weather import schedule, training_levels, weather_plan


class DataTests(unittest.TestCase):
    def test_no_shared_drive(self):
        rows = [dict(split=s, sequence="seq_1", frame=str(i))
                for i, s in enumerate(["train", "test"])]
        with self.assertRaisesRegex(ValueError, "more than one split"):
            check_split(rows)

    def test_mask_ids(self):
        raw = np.array([0, 1, 2, 7, 10, 255], dtype=np.uint8)
        np.testing.assert_array_equal(labels(raw), [0, 1, 2, 2, 2, 255])
        with self.assertRaises(ValueError):
            labels(np.array([11], dtype=np.uint8))

    def test_balanced_weather(self):
        """Check that each frame sees all four views in a four-epoch cycle."""
        plans = [schedule(1932, 4, archive=old) for old in (True, False)]
        plans.append(np.stack([weather_plan(SEED, epoch) for epoch in range(1, 5)]))
        for plan in plans:
            for view in range(4):
                self.assertTrue(((plan == view).sum(axis=0) == 1).all())
            self.assertTrue(((plan == 0).sum(axis=1) == 483).all())
        # The batch-8 run balances the three weather types over four epochs.
        np.testing.assert_array_equal(np.bincount(plans[1][0]), [483, 476, 486, 487])
        for kind in ("rain", "fog", "low_light"):
            np.testing.assert_array_equal(np.bincount(training_levels(kind, 1932)), [644] * 3)

    @unittest.skipUnless(find_spec("cv2"), "OpenCV required")
    def test_rotation_and_scale(self):
        gt = np.zeros((90, 160), dtype=np.uint8)
        gt[60:80, 40:60] = 2
        rgb = np.repeat((gt * 100)[:, :, None], 3, axis=2)
        image, target = rotate(rgb, gt, 7)
        self.assertEqual(target[0, 0], 255)
        self.assertTrue(np.isin(target, [0, 2, 255]).all())
        self.assertGreater(image[:, :, 0][target == 2].mean(), 180)
        for i in range(8):
            image, target = transform(rgb, gt, "scale", SEED, 1, i)
            self.assertEqual(target.shape, gt.shape)
            self.assertTrue(np.isin(target, [0, 2, 255]).all())
            self.assertTrue((image[target == 255] == 0).all())

    @unittest.skipUnless(find_spec("torch"), "PyTorch required")
    def test_batch_rotation(self):
        """Check that rotated obstacle pixels stay aligned with their labels."""
        import torch

        gt = torch.zeros((8, 90, 160), dtype=torch.long)
        gt[:, 60:80, 40:60] = 2
        rgb = gt[:, None].float().repeat(1, 3, 1, 1)
        image, target = rotate_batch(rgb, gt, np.random.default_rng(SEED))
        self.assertEqual(set(target.unique().tolist()), {0, 2, 255})
        self.assertGreater(image[:, 0][target == 2].mean().item(), 1.8)

    @unittest.skipUnless(SOD.exists() and find_spec("albumentations"), "SOD and Albumentations required")
    def test_saved_views(self):
        """Compare cached images and masks with fresh renders from the zip."""
        for split, width, condition in [("train", 640, "rain"), ("test", 960, "fog_medium"),
                                        ("test", 1280, "snow_medium")]:
            saved = SODDataset(split, width)
            source = SODDataset(split, width, use_cache=False)
            self.assertEqual(source.mask(0).shape, (720, 1280))
            np.testing.assert_array_equal(saved.image(0, condition), source.image(0, condition))
            np.testing.assert_array_equal(saved.pair(0)[1], source.pair(0, condition)[1])
