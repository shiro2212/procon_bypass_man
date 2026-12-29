"""Rotation and partial occlusion with a synthetic four-band marker."""
from math import dist
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from appearance import Target, _stripe_stack
from follow import Seed
from outline import initial_height


def marker(x=960, shift=0, bands=4, gap=False, feet=True):
    a = np.zeros((1080,1920,3),np.uint8)
    cv.ellipse(a,(x,540),(44,80),0,0,360,(22,186,202),-1)
    for dy in [-38,-20,-2,16][:bands]:
        cv.ellipse(a,(x+shift,540+dy),(21,5),0,0,360,(26,22,30),-1)
    if gap:
        a[598:604] = 0
        if not feet:
            a[604:] = 0
    return a


def tilted(x=960,count=4,opposite=False):
    image = np.zeros((1080,1920,3),np.uint8)
    cv.ellipse(image,(x,540),(49,80),0,0,360,(22,186,202),-1)
    for n in range(count):
        center = x+(-1 if opposite else 1)*(4*n-6)
        cv.ellipse(image,(center,509+17*n),(21,5),0,0,360,(72,30,42),-1)
    return image


def upright(shift):
    image = np.zeros((1080,1920,3),np.uint8)
    cv.ellipse(image,(960,540),(35,80),0,0,360,(22,186,202),-1)
    for n in range(4):
        cv.ellipse(image,(960+shift,509+17*n),(21,5),0,0,360,(72,30,42),-1)
    return image


class TiltedTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.ref = Target(tilted(),Seed(960,540,160))
        self.assertIsNotNone(self.ref.side)

    def test_offset_upright_bars_require_both_ends_and_a_unique_axis(self):
        pos = (960,540)
        side = upright(11)
        self.assertEqual(initial_height(side,pos),(161,False))
        self.assertIsNotNone(Target(side,Seed(*pos,161)).side)
        self.assertIsNone(_stripe_stack(side,pos,161,allow_offset=False))
        self.assertIsNone(_stripe_stack(upright(0),pos,161))
        with self.assertRaises(ValueError):
            initial_height(upright(0),pos)
        side[:485] = 0
        self.assertIsNone(_stripe_stack(side,pos,161))

    def test_narrow_tip_refines_level_bars_only_when_body_agrees(self):
        pos = (960,540)
        _,height,pose = _stripe_stack(upright(11),pos,161)
        for offset,expected in ((-8,956),(8,964),(-17,960),(17,960)):
            with self.subTest(offset=offset):
                image = upright(11)
                image[:471] = np.roll(image[:471],offset,axis=1)
                center,_,_ = _stripe_stack(image,pos,height,pose)
                self.assertAlmostEqual(center[0],expected,delta=.25)

    def test_dense_base_requires_previous_pose_and_consistent_direction(self):
        pos = (960,540)
        _,height,pose = _stripe_stack(tilted(),pos,160)
        # Four visible rows suffice at full resolution, only two when
        # subsampled. A conflicting shift or just two rows cannot qualify.
        for rows,shift,accept in ((4,7,True),(2,7,False),(4,-7,False)):
            with self.subTest(rows=rows,shift=shift):
                image = tilted()
                image[574:595] = np.roll(image[574:595],shift,axis=1)
                image[574+rows:595] = 0
                self.assertIsNone(_stripe_stack(image,pos,height))
                result = _stripe_stack(image,pos,height,pose)
                self.assertEqual(result is not None,accept)
                if result:
                    self.assertLess(dist(result[0],pos),2.)

    def test_shift_with_intact_bars(self):
        for x in (966,971,968):
            self.assertLess(dist(self.ref.locate(tilted(x),(960,540)),(x,540)),1.)

    def test_lost_stripe_or_reverse_pose(self):
        for image in (tilted(965,3),tilted(965,opposite=True)):
            self.assertIsNone(self.ref.locate(image,(960,540)))

    def test_reject_two_parallel_stacks(self):
        image = tilted()
        for n in range(4):
            cv.ellipse(image,(1006+4*n,509+17*n),(21,5),0,0,360,(72,30,42),-1)
        self.assertIsNone(self.ref.locate(image,(960,540)))

    def test_cannot_match_by_bars_alone(self):
        image = tilted()
        image[566:610] = 0
        self.assertIsNone(self.ref.locate(image,(960,540)))
        # Even with surviving upper and lower outlines, losing the
        # yellow fill across the body must invalidate the original match.
        image = tilted()
        crop = image[505:571]
        crop[crop[:,:,1]>100] = 0
        self.assertIsNone(self.ref.locate(image,(960,540)))


class AppearanceTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.pos = (960,540)
        self.target = Target(marker(),Seed(*self.pos,160))
        # Exercise the additional verification only after the original
        # template matched at initialization and now declines a frame.
        primary = patch.object(self.target.ref,"locate",return_value=None)
        primary.start()
        self.addCleanup(primary.stop)

    def test_follow_apex_while_stripes_slide(self):
        initial = self.target.ref.target.copy()
        previous = self.pos
        for n in range(1,8):
            x = 960+n*4
            found = self.target.locate(marker(x,2*n),previous)
            self.assertLess(dist(found,(x,540)),1.)
            previous = found
        np.testing.assert_array_equal(self.target.ref.target,initial)

    def test_asymmetric_fin_requires_continuous_bars_and_apex(self):
        target = Target(marker(),Seed(*self.pos,160))
        image = marker()
        image[535:545,1003:1026] = (22,186,202)
        self.assertLess(dist(target.locate(image,self.pos),self.pos),2.)
        # The template alone cannot override a large shift without
        # corroboration from the immediately preceding observation.
        target.previous_shift = None
        self.assertIsNone(target.locate(image,self.pos))

    def test_disconnected_feet_still_visible(self):
        center = self.target.locate(marker(gap=True),self.pos)
        self.assertLess(dist(center,self.pos),1.)

    def test_never_invent_missing_feet(self):
        self.assertIsNone(self.target.locate(marker(gap=True,feet=False),self.pos))

    def test_abrupt_stripe_jump(self):
        self.assertIsNone(self.target.locate(marker(shift=14),self.pos))

    def test_missing_band_then_no_stale_recovery(self):
        self.assertIsNone(self.target.locate(marker(bands=3),self.pos))
        self.assertIsNone(self.target.locate(marker(),self.pos))

    def test_different_object_or_missing_shape(self):
        self.assertIsNone(self.target.locate(marker(1040),self.pos))
        self.assertIsNone(self.target.locate(marker(),self.pos))


if __name__=="__main__":
    unittest.main()
