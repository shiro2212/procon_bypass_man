"""Training geometry checks on synthetic images, independent of torch and YOLO."""
from pathlib import Path
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
from enemy_finetune import view, WIDTHS


class TrainingGeometryTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1080, 1920, 3), np.uint8)

    def test_full_image_letterbox_and_horizontal_flip(self):
        box = (120, 180, 360, 420)
        image, labels = view(self.image, [box], 1920, False, random.Random(1))
        self.assertEqual(image.shape, (640, 640, 3))
        self.assertTrue(np.all(image[:140] == 114) and np.all(image[500:] == 114))
        self.assertFalse(np.any(image[140:500]))
        np.testing.assert_allclose(labels, [[80/640, 240/640, 80/640, 80/640]])
        _, mirrored = view(self.image, [box], 1920, True, random.Random(1))
        np.testing.assert_allclose(mirrored, [[560/640, 240/640, 80/640, 80/640]])

    def test_boxes_stay_aligned_with_noncentral_crops(self):
        for x, y in [(0, 0), (790, 455), (1850, 990)]:
            image = self.image.copy()
            image[y:y+90, x:x+70] = 255
            for width in set(WIDTHS):
                for flip in (True, False):
                    sample, ((u,v,w,h),) = view(image, [(x,y,x+70,y+90)], width, flip, random.Random(3))
                    yy, xx = np.where(sample[:,:,0] > 128)
                    outline = [xx.min(), yy.min(), xx.max()+1, yy.max()+1]
                    expected = [(u-w/2)*640, (v-h/2)*640, (u+w/2)*640, (v+h/2)*640]
                    np.testing.assert_allclose(outline, expected, atol=1)

    def test_spread_out_boxes_fall_back_to_whole_frame(self):
        boxes = [(0,0,120,80), (1800,950,1920,1080)]
        _, labels = view(self.image, boxes, 1152, True, random.Random(0))
        _, full = view(self.image, boxes, 1920, True, random.Random(0))
        self.assertEqual(labels, full)
        self.assertEqual(len(labels), 2)


if __name__ == "__main__":
    unittest.main()
