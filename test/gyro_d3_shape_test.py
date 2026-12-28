"""Synthetic charts for the offline shape probe. No recordings required."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from selection import Detection
from shape_probe import shape_candidates


YELLOW = (28, 175, 210)


def chart(x=960, y=540, h=140, color=YELLOW, *, feet=False, occluded=False):
    a = np.zeros((1080, 1920, 3), np.uint8)

    def xy(u, v):
        return round(x+u*h), round(y+(v-.5)*h)

    height = .81 if feet else .98
    profile = [(0, .03), (.08, .12), (.24, .18), (.68, .26), (height, .22)]
    outline = [xy(-u, v) for v, u in profile]+[xy(u, v) for v, u in reversed(profile)]
    cv.fillPoly(a, [np.int32(outline)], color)
    if feet:
        for center in (-.15, 0., .15):
            cv.rectangle(a, xy(center-.05, .91), xy(center+.05, .99), color, -1)
    if occluded:
        cv.rectangle(a, xy(-.3, .32), xy(-.05, .55), (155, 42, 88), -1)
        cv.circle(a, xy(.12, .58), round(.08*h), (100, 70, 145), 3)
    return a


class ShapeTest(unittest.TestCase):
    def test_profile_at_different_scales_and_partial_occlusion(self):
        for h in (65, 90, 135, 220, 290):
            for cover in (False, True):
                with self.subTest(h=h, cover=cover):
                    d, = shape_candidates(chart(h=h, occluded=cover), [])
                    self.assertAlmostEqual(d.x, 960, delta=2)
                    self.assertAlmostEqual(d.y, 540, delta=.05*h)
                    self.assertAlmostEqual(d.h, h, delta=.10*h)

    def test_separate_feet_recover_center(self):
        d, = shape_candidates(chart(h=180, feet=True), [])
        self.assertAlmostEqual(d.y, 540, delta=3)
        self.assertAlmostEqual(d.h, 180, delta=5)

    def test_no_duplicate_or_mutation(self):
        a = cv.bitwise_or(chart(), chart(x=1110))
        copy = a.copy()
        first = Detection(963, 537, 80, 140, .90)
        existing = [first]
        other, = shape_candidates(a, existing)
        self.assertAlmostEqual(other.x, 1110, delta=2)
        self.assertEqual(existing, [first])
        np.testing.assert_array_equal(a, copy)

    def test_reject_clutter_and_out_of_range_targets(self):
        a = np.zeros((1080, 1920, 3), np.uint8)
        cv.rectangle(a, (330, 290), (400, 455), YELLOW, -1)
        cv.circle(a, (1330, 581), 55, YELLOW, -1)
        cv.ellipse(a, (770, 707), (35, 70), 0, 0, 360, YELLOW, -1)
        self.assertFalse(list(shape_candidates(a, [])))
        for kwargs in (dict(color=(95, 10, 19)), dict(color=(30, 69, 80)),
                       dict(color=(170, 198, 210)), dict(h=36), dict(h=360),
                       dict(x=166), dict(y=980)):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(list(shape_candidates(chart(**kwargs), [])))

    def test_reject_wrong_format(self):
        for image in (None, chart()[::2, ::2], chart()[:, :, 0], chart().astype(np.float32)):
            with self.assertRaises(ValueError):
                list(shape_candidates(image, []))


if __name__ == "__main__":
    unittest.main()
