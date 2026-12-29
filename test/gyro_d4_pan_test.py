"""Synthetic pan checks. No recordings, controller or capture device."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from appearance import Target
from follow import Seed, observe
from pan import near_step, pan_step, shelf_step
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

    @patch("follow.displacement",return_value=None)
    def test_disagreeing_posts_need_independent_motion_without_speed(self,_):
        def run(offset,other=None,missing=False,near=False):
            def frames():
                for k,x in enumerate(self.path):
                    image = scene(x,marker=not (missing and k==5),
                                  other=other if k==5 else None)
                    # Either post can lag during the same fast step.
                    image[410:455,x-5:x+5] = 70
                    delta = offset if k>=5 else 0
                    for post in (x+(delta if near else 0),x+180+(0 if near else delta)):
                        image[410:455,post-5:post+5] = 12
                    yield k/60,image
            return list(observe(frames(),0,self.seed))

        rows = run(-10)
        self.assertTrue(rows[4].shelf)
        self.assertAlmostEqual(rows[5].center[0],self.path[5],delta=2)
        self.assertFalse(rows[5].shelf)
        self.assertIsNone(rows[5].flow)
        self.assertIsNone(rows[5].relative)
        self.assertIsNone(rows[5].velocity)
        self.assertTrue(rows[6].shelf)
        for rows in (run(-14),run(-10,other=818),run(-10,missing=True),
                     run(-10,other=818,missing=True),run(-10,other=818,near=True)):
            self.assertIsNotNone(rows[4].center)
            self.assertTrue(all(r.center is None for r in rows[5:]))

    @patch("follow.displacement",return_value=None)
    def test_shelf_body_requires_original_stripes_and_recent_motion(self,_):
        # Force a miss only on the ordinary appearance path. The auxiliary
        # check must still use the actual pixels and the original reference.
        locate = Target.locate
        def run(dx,post=True,striped=True,other=None):
            frames = [scene(760+dx*k,post=post and k==0,other=other if k==5 else None)
                      for k in range(8)]
            if not striped:
                for k,im in enumerate(frames):
                    x = 760+dx*k
                    im[346:353,x-11:x+12] = (12,183,198)
            def ordinary(target,image,anchor):
                return None if image is frames[5] else locate(target,image,anchor)
            with patch.object(Target,"locate",ordinary):
                return list(observe(((k/60,im) for k,im in enumerate(frames)),0,self.seed))

        rows = run(10)
        self.assertAlmostEqual(rows[5].center[0],810,delta=2)
        self.assertFalse(rows[5].shelf)
        self.assertIsNone(rows[5].flow)
        self.assertIsNone(rows[5].relative)
        self.assertIsNone(rows[5].velocity)
        for rows in (run(3),run(10,post=False),run(10,striped=False),
                     run(20,other=810)):
            self.assertIsNotNone(rows[4].center)
            self.assertTrue(all(r.center is None for r in rows[5:]))

    def test_short_body_step_rejects_weak_or_conflicting_motion(self):
        before = scene(760)
        after = scene(770)
        prior = [(10,0)]*3
        self.assertEqual(shelf_step(before,after,(760,360),80,prior),(10,0))
        for image,steps in ((after,prior[:2]),(after,[(2,0)]*3),
                            (scene(751),prior),(scene(784),prior),
                            (scene(770,marker=False),prior)):
            self.assertIsNone(shelf_step(before,image,(760,360),80,steps))


if __name__=="__main__":
    unittest.main()
