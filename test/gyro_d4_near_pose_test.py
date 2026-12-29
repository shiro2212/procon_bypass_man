"""Large slanted balloons against occlusions, clipping and competing matches."""
from math import dist
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from appearance import Target
from follow import Seed
import near_pose


def balloon(x=960, y=540, angle=10, count=4, scale=1.):
    image = np.zeros((1080,1920,3),np.uint8)
    def size(w,h):
        return round(w*scale),round(h*scale)
    cv.ellipse(image,(x,y),size(44,80),angle,0,360,(22,186,202),-1)
    for offset in [-38,-20,-2,16][:count]:
        cv.ellipse(image,(x,y+round(offset*scale)),size(21,5),0,0,360,(26,22,30),-1)
    return image


class NearPoseTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.target = Target(balloon(),Seed(960,540,160))
        self.assertTrue(self.target.check_pose)

    def test_short_proposal_keeps_a_valid_frontal_match(self):
        with patch("appearance.outlines",return_value=[((960.,530.),140)]):
            ref = Target(balloon(angle=0),Seed(960,540,160))
        self.assertFalse(ref.check_pose)
        with patch("near_pose.profile") as alternate:
            self.assertIsNone(ref.locate(np.zeros((1080,1920,3),np.uint8),(960,540)))
            alternate.assert_not_called()

    def test_frontal_pose_with_separated_feet(self):
        image = balloon(angle=0)
        image[596:601] = 0
        target = Target(image,Seed(960,540,160))
        self.assertTrue(target.check_pose)
        self.assertLess(dist(target.locate(image,(960,540)),(960,540)),1.)
        image[591:] = 0
        self.assertIsNone(target.locate(image,(960,540)))

    def test_competition_measured_in_normalized_coordinates(self):
        image = balloon(scale=1.5)
        original = Target(image,Seed(960,540,240)).ref.target
        best = near_pose._search(image,(960,540),original,240)
        for shift,accept in ((8,True),(16,False)):
            proposal = (best[0]-.02,(960+shift,540),229,*best[3:])
            with patch.object(near_pose,"_search",side_effect=[best,proposal,None]):
                result = near_pose.locate(image,(960,540),original,240)
            self.assertEqual(result is not None,accept)
            if accept:
                self.assertEqual(len(result),3)

    def test_changes_in_scale_and_position_keep_initial_identity(self):
        initial = self.target.ref.target.copy()
        center = (960,540)
        for x,s in [(970,.955),(977,.91),(968,.955)]:
            center = self.target.locate(balloon(x,scale=s),center)
            self.assertLess(dist(center,(x,540)),1.5)
        np.testing.assert_array_equal(initial,self.target.ref.target)

    def test_search_can_overlap_frame_border_but_target_cannot(self):
        target = Target(balloon(y=980),Seed(960,980,160))
        self.assertLess(dist(target.locate(balloon(y=982),(960,980)),(960,982)),1.)
        self.assertIsNone(target.locate(balloon(y=1005),(960,982)))

    def test_occlusion_or_loss(self):
        for rows,cols in [(slice(None,485),slice(None)), (slice(586,None),slice(None)),
                          (slice(None),slice(994,None))]:
            image = balloon()
            image[rows,cols] = 210
            self.assertIsNone(self.target.locate(image,(960,540)))
        for image in (balloon(count=3),balloon(angle=-10),balloon(x=1050),
                      np.zeros((1080,1920,3),np.uint8)):
            self.assertIsNone(self.target.locate(image,(960,540)))

    def test_marginal_peak_needs_one_sided_spill_and_intact_body(self):
        image = balloon()
        pos = (960,540)
        original = self.target.ref.target
        hit = near_pose._search(image,pos,original,160,split=True,measured=True)
        def match(sides,*,cut=False,rival=.30,measured=True):
            area,bgr = hit[4].copy(),hit[5].copy()
            for side in sides:
                area[12:-12,side,0] = .5
                bgr[12:-12,side] = (22,186,202)
            if cut:
                area[:,:18] = 0
                bgr[:,:18] = 0
            candidate = (.53,hit[1],160,rival,area,bgr)
            with patch.object(near_pose,"_search",side_effect=[candidate,None,None]):
                return near_pose.locate(image,pos,original,160,split=True,measured=measured)
        left,right = np.s_[:5],np.s_[-5:]
        for side in (left,right):
            self.assertIsNotNone(match([side]))
            self.assertIsNone(match([side],measured=False))
            self.assertIsNone(match([side],rival=.40))
        self.assertIsNone(match([]))
        self.assertIsNone(match([left,right]))
        self.assertIsNone(match([right],cut=True))

    def test_reject_competing_matches_within_and_across_scales(self):
        pos = (960,540)
        original = self.target.ref.target
        image = balloon()
        best = near_pose._search(image,pos,original,160)
        tied = (best[0]-.05,(972,540),153,*best[3:])
        near_tie = (*best[:3],best[0]-.08,*best[4:])
        for hits in [(best,tied,None),(near_tie,None,None)]:
            with patch.object(near_pose,"_search",side_effect=hits):
                self.assertIsNone(self.target.locate(image,pos))


if __name__=="__main__":
    unittest.main()
