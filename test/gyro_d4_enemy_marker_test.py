"""Geometric teammate pointer checks on synthetic HUD pixels."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_marker import teammate
from enemy_track import Detection, Tracker


def scene(*,pointer=True,name=True,up=False):
    im = np.full((1080,1920,3),40,np.uint8)
    if name:
        cv.putText(im,"A",(491,289),cv.FONT_HERSHEY_DUPLEX,.72,(255,255,255),2)
    if pointer:
        pts = np.array([[495,296],[505,296],[500,305]],np.int32)
        if up:
            pts[:,1] = 601-pts[:,1]
        cv.fillConvexPoly(im,pts,(245,245,245))
    return im


class MarkerTest(unittest.TestCase):
    def test_requires_both_parts_above_head(self):
        box = (472,310,528,396)
        self.assertTrue(teammate(scene(),box))
        for im in (scene(name=False),scene(pointer=False),scene(up=True)):
            self.assertFalse(teammate(im,box))
        for b in ((497,310,553,396),(472,393,528,479),(0,0,30,40),(1880,300,1920,341)):
            self.assertFalse(teammate(scene(),b))

    def test_rejection_breaks_only_one_identity(self):
        person = Detection((472,310,528,396),.54)
        other = Detection((620,305,682,387),.44)
        tracker = Tracker()
        for i in range(5):
            before = tracker.update(i,i/60,[person,other])
        self.assertEqual(len(before),2)
        self.assertTrue(all(r.prediction for r in before))
        image = scene()
        kept, = tracker.update(5,5/60,[person,other],teammate=lambda box:teammate(image,box))
        self.assertEqual(kept.id,before[1].id)
        self.assertIsNotNone(kept.prediction)
        self.assertEqual(tracker.vetoed,1)
        self.assertFalse(tracker.update(6,6/60,[person])[0].confirmed)


if __name__=="__main__":
    unittest.main()
