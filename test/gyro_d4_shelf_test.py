"""Shelf reference checks on artificial solid shapes. No recordings or devices."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from shelf import Shelf


CENTER = (960,400)
SEED = SimpleNamespace(x=960,y=400,h=100)


def scene(*posts, y=400, edge=True, floor=100):
    wall = np.full((1080,1920,3),floor,dtype=np.uint8)
    if edge:
        wall[y+55:y+66,:] = 17
    for x in posts:
        wall[y+60:y+118,x-5:x+6] = 12
    return wall


class ShelfTest(unittest.TestCase):
    def test_neutral_and_signed_subpixel_displacements(self):
        ref = scene(960)
        before = ref.copy()
        for dx,dy in ((0,0),(9,-6),(-18,13),(2.35,1.5)):
            with self.subTest(dx=dx,dy=dy):
                subject = Shelf(ref,SEED)
                image = cv.warpAffine(ref,np.float32([[1,0,dx],[0,1,dy]]),(1920,1080))
                np.testing.assert_allclose(subject.step(image,CENTER),(dx,dy),atol=.2)
        np.testing.assert_array_equal(ref,before)

    def test_edge_alone_or_free_post_is_not_an_anchor(self):
        for blank in (scene(),scene(960,edge=False),scene(960,floor=20)):
            subject = Shelf(blank,SEED)
            self.assertIsNone(subject.step(scene(960),CENTER))

    def test_large_objects_and_cropped_reference_are_ineligible(self):
        for h,y in ((59,400),(131,400),(100,940)):
            seed = SimpleNamespace(x=960,y=y,h=h)
            ref = scene(960,y=y)
            self.assertIsNone(Shelf(ref,seed).step(ref,(960,y)))

    def test_lost_ambiguous_or_large_jump_cannot_rearm(self):
        ref = scene(960)
        for posts in ((),(938,982),(994,),(925,)):
            with self.subTest(posts=posts):
                subject = Shelf(ref,SEED)
                self.assertIsNone(subject.step(scene(*posts),CENTER))
                self.assertIsNone(subject.step(ref,CENTER))

    def test_switch_to_other_visible_support_uses_its_own_increment(self):
        # The two supports have different apparent drifts. Switching the
        # closest support cannot introduce their 300px separation as motion.
        subject = Shelf(scene(810,1110),SEED)
        samples = [
            ((803,1122), (840,400), -7),
            ((799,1132), (1060,400), 10),
            ((794,), (1100,400), -5),
            ((792,1135), (1100,400), -2),
        ]
        for posts,center,dx in samples:
            np.testing.assert_allclose(subject.step(scene(*posts),center),(dx,0),atol=.1)

    def test_ambiguous_match_does_not_discard_other_valid_support(self):
        subject = Shelf(scene(810,1110),SEED)
        left = (810,400)
        np.testing.assert_allclose(subject.step(scene(788,832,1115),left),(5,0),atol=.1)
        self.assertIsNone(subject.step(scene(810),left))


if __name__=="__main__":
    unittest.main()
