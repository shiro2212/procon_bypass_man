"""Synthetic pan checks. No recordings, controller or capture device."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Seed, observe
from pan import near_step, pan_step
from shelf import Shelf


def scene(x,y=360,post=True,marker=True,other=None):
    a = np.full((1080,1920,3),70,np.uint8)
    if post:
        a[y+43:y+52,:] = 14
        a[y+50:y+95,x-5:x+5] = 12
    for cx in (x if marker else None,other):
        if cx is None:
            continue
        cv.ellipse(a,(cx,y),(21,40),0,0,360,(12,183,198),-1)
        for k in range(4):
            cv.ellipse(a,(cx,y-20+9*k),(10,2),0,0,360,(35,22,23),-1)
    return a


class PanTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.seed = Seed(760,360,80)
        self.path = [760,764,775,796,826,867,913,963]

    @patch("follow.displacement",return_value=None)
    def test_coherent_motion_preserves_identity(self,_):
        rows=list(observe(((k/60,scene(x)) for k,x in enumerate(self.path)),0,self.seed))
        self.assertTrue(all(r.shelf for r in rows[1:]))
        for row,x in zip(rows,self.path):
            self.assertAlmostEqual(row.center[0],x,delta=2)
        self.assertLess(abs(rows[-1].relative[0]),10)

    @patch("follow.displacement",return_value=None)
    def test_lost_marker_or_post_suspends_track(self,_):
        for attr in ('post','marker'):
            frames=((k/60,scene(x,**{attr:k!=5})) for k,x in enumerate(self.path))
            rows=list(observe(frames,0,self.seed))
            self.assertIsNotNone(rows[4].center)
            self.assertTrue(all(r.center is None for r in rows[5:]))

    @patch("follow.displacement",return_value=None)
    def test_old_position_must_be_free_of_rivals(self,_):
        frames=((k/60,scene(x,other=798 if k==5 else None))
                for k,x in enumerate(self.path))
        rows=list(observe(frames,0,self.seed))
        self.assertIsNotNone(rows[4].center)
        self.assertTrue(all(r.center is None for r in rows[5:]))

    def test_fast_post_needs_recent_speed_and_consistent_direction(self):
        for dx in (-46,56):
            ref=Shelf(scene(760),self.seed)
            for x in (776,803):
                self.assertIsNotNone(ref.step(scene(x),(760,360)))
            self.assertIsNone(ref.step(scene(803+dx),(803,360)))
            self.assertIsNone(ref.step(scene(803),(803,360)))

    def test_large_vertical_pan_and_single_jump(self):
        ref=Shelf(scene(760),self.seed)
        for y in (375,400,435,480):
            self.assertIsNotNone(ref.step(scene(760,y),(760,360)))
        p=(760,400)
        steps=[(1,18),(1,30),(1,39)]
        self.assertTrue(pan_step(p,(765,444),(1,43),steps))
        for ref in (None,(4,2),(19,0),(4,29)):
            self.assertFalse(pan_step(p,(765,444),ref,steps))
        self.assertFalse(pan_step(p,(765,444),(1,43),[(0,-35)]*3))

    def test_near_patch_not_matched_with_one_step_or_competition(self):
        rng=np.random.default_rng(98)
        patch=rng.integers(0,255,(93,61,3),np.uint8)
        p=(765,460)
        steps=[(1,-9),(0,-19),(0,-34)]
        def frame(*ys):
            a=np.zeros((1080,1920,3),np.uint8)
            for y in ys:
                a[y-46:y+47,735:796]=patch
            return a
        before=frame(460)
        self.assertEqual(near_step(before,frame(419),p,120,steps),(0,-41))
        self.assertIsNone(near_step(before,frame(419),p,120,steps[1:]))
        self.assertIsNone(near_step(before,frame(413,507),p,120,steps))
        self.assertIsNone(near_step(before,frame(500),p,120,steps))
        self.assertIsNone(near_step(before,frame(419),(0,0),120,steps))


if __name__=="__main__":
    unittest.main()
