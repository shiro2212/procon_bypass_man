"""Synthetic diagnostic geometry only. No video, camera, or commands."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import marker


WHITE = (245,245,245)
MAGENTA = (236,58,211)
ARMS = ((-1,-1),(-1,1),(1,-1),(1,1))


def draw(image, x, y, radius=18, color=MAGENTA, arms=ARMS):
    cv.circle(image,(x,y),2,color,-1)
    for u,v in arms:
        start = x+u*(radius-5),y+v*(radius-5)
        end = x+u*(radius+5),y+v*(radius+5)
        cv.line(image,start,end,WHITE,2)


class Marker(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1080,1920,3),np.uint8)
        self.roi = self.frame[340:740,760:1160]

    def test_crop_and_full_are_absolute_and_read_only(self):
        for x,y,r in ((960,540,12),(880,496,20),(1000,590,29)):
            self.frame.fill(0)
            draw(self.frame,x,y,r)
            before = self.frame.copy()
            self.assertEqual(marker.locate_crop(self.roi),(float(x),float(y)))
            self.assertEqual(marker.locate(self.frame),(float(x),float(y)))
            np.testing.assert_array_equal(self.frame,before)

    def test_no_dot_wrong_color_or_rings(self):
        self.assertIsNone(marker.locate(self.frame))
        for color in (WHITE,(100,235,20),(0,0,0)):
            draw(self.roi,200,180,color=color)
            self.assertIsNone(marker.locate_crop(self.roi))
        self.frame.fill(0)
        cv.circle(self.roi,(200,180),16,WHITE,2)
        self.assertIsNone(marker.locate_crop(self.roi))
        draw(self.roi,200,180,arms=())
        cv.circle(self.roi,(200,180),23,WHITE,2)
        self.assertIsNone(marker.locate_crop(self.roi))

    def test_ambiguous_or_cut(self):
        draw(self.roi,125,190)
        draw(self.roi,260,185)
        self.assertIsNone(marker.locate_crop(self.roi))
        self.frame.fill(0)
        for x,y in ((6,6),(395,210),(210,397)):
            draw(self.roi,x,y)
        self.assertIsNone(marker.locate_crop(self.roi))

    def test_incomplete_or_crossed(self):
        for arm in ARMS:
            self.frame.fill(0)
            draw(self.roi,205,201,arms=[v for v in ARMS if v!=arm])
            self.assertIsNone(marker.locate_crop(self.roi))
        for sx,sy in ARMS:
            cv.line(self.roi,(205,201),(205+sx*27,201+sy*27),WHITE,2)
        draw(self.roi,205,201,arms=())
        self.assertIsNone(marker.locate_crop(self.roi))

    def test_bad_format(self):
        for src in (None,self.roi,self.frame.astype(np.float32),self.frame[:,:,1]):
            with self.assertRaises(ValueError):
                marker.locate(src)
        for src in (self.frame,None,self.roi[:300],self.roi.astype(float)):
            with self.assertRaises(ValueError):
                marker.locate_crop(src)


if __name__ == "__main__":
    cv.setNumThreads(2)
    unittest.main()
