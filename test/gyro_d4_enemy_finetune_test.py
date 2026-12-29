"""Training geometry checks on synthetic images, independent of torch and YOLO."""
from pathlib import Path
import random
import sys
import unittest
from tempfile import TemporaryDirectory
from importlib.util import find_spec

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
from enemy_finetune import digest, minibatch, view, WIDTHS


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

    @unittest.skipUnless(find_spec("torch"), "Training dependency not installed")
    def test_hard_negative_adds_pixels_not_boxes_or_rng_changes(self):
        import cv2 as cv
        import torch

        with TemporaryDirectory() as folder:
            root = Path(folder)
            images = root / "images" / "sample"
            images.mkdir(parents=True)
            pos, neg = images / "sample_000001.jpg", images / "sample_000002.jpg"
            self.assertTrue(cv.imwrite(str(pos), self.image))
            self.image[:, :960] = 255
            self.assertTrue(cv.imwrite(str(neg), self.image))
            box = [160, 370, 202, 432]
            original = dict(filename=pos.name, sha256=digest(pos), boxes=[box])
            extra = dict(filename=neg.name, sha256=digest(neg), boxes=[], hits=[dict(box=box)])
            a, b = random.Random(11), random.Random(11)
            before = minibatch(root, [original], 2, a)
            mixed = minibatch(root, [original], 2, b, [(extra, True)])
            self.assertEqual(a.getstate(), b.getstate())
            self.assertEqual(mixed["img"].shape[0], 2)
            self.assertTrue(torch.equal(before["img"][0], mixed["img"][0]))
            self.assertEqual(mixed["img"][1, 0, 320, 25].item(), 0.)
            self.assertEqual(mixed["img"][1, 0, 320, 600].item(), 1.)
            for key in ("batch_idx", "bboxes", "cls"):
                self.assertTrue(torch.equal(before[key], mixed[key]))
            for change in (dict(sha256="stale"), dict(boxes=[box]), dict(hits=[])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    minibatch(root, [original], 0, a, [(dict(extra, **change), False)])


if __name__ == "__main__":
    unittest.main()
