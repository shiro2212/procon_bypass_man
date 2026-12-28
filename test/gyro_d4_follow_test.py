"""Offline single-target tracking, ambiguity, loss and recording boundaries."""
from math import dist
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Seed, consistent_step, observe, relative_speed, replay
from appearance import Target

START = Seed(960,540,100)


def chart(*centers, size=100, background=0):
    a = np.full((1080,1920,3),background,np.uint8)
    for cx in centers:
        x,y = round(cx),540
        u,v = round(size*.28),size//2
        a[y-v:y+v,x-u:x+u] = (18,152,182)
        for i in (-22,-10,2,14):
            k = y+round(i*size/100)
            a[k-3:k+3,x-u//2:x+u//2] = (20,20,20)
    return a


def run(frames,times=None):
    if times is None:
        times = [n/60 for n in range(len(frames))]
    return list(observe(zip(times,frames),0,START))


class FollowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cls.start = chart(960)

    def test_scale_and_position(self):
        rows = run([chart(960+i*3,size=100+2*i) for i in range(12)])
        self.assertEqual(len(rows),12)
        for i,r in enumerate(rows):
            self.assertFalse(r.stop)
            self.assertLess(dist(r.center,(960+i*3,540)),2)
            self.assertIsNone(r.velocity)  # No usable texture.

    def test_no_reacquisition_even_if_the_same_card_returns(self):
        for bad in (chart(),chart(1002),chart(961,size=64),self.start,
                    self.start[::2],self.start.astype(np.float32)):
            rows = run([self.start,bad,chart(963)])
            self.assertTrue(rows[1].stop)
            self.assertEqual(rows[2].stop,rows[1].stop)
            self.assertIsNone(rows[2].center)
            self.assertIsNone(rows[2].velocity)

    def test_large_scale_requires_prior_agreement_for_longer_steps(self):
        pos = (960,540)
        prior = [(9.,0.),(10.,1.),(9.,0.)]
        ref = Target(chart(960,size=150),Seed(*pos,150))
        self.assertLess(dist(ref.locate(chart(970,size=150),pos),(970,540)),2)
        self.assertTrue(consistent_step(pos,(973,540),pos,150,prior))
        for x,h,steps in ((973,100,prior),(973,150,prior[:2]),(947,150,prior),
                          (977,180,prior),(973,150,prior[:2]+[(-3,0)])):
            self.assertFalse(consistent_step(pos,(x,540),pos,h,steps))

    def test_time_discontinuity(self):
        for stamp in (0,.008,.033,float("nan")):
            rows = run([self.start,chart(962),chart(964)],[0,stamp,.05])
            self.assertEqual(rows[1].stop,"PTS間隔")
            self.assertIsNone(rows[-1].center)

    def test_two_candidates_and_bad_seed(self):
        rows = run([self.start,chart(930,990),chart(963)])
        self.assertIsNone(rows[1].center)
        self.assertIsNone(rows[2].center)
        for seed in (Seed(100,120,100), Seed(960,540,48), Seed(float("nan"),0,100)):
            with self.assertRaises(ValueError):
                Target(self.start,seed)

    @patch("follow.displacement",return_value=(2.,0.))
    def test_pan_is_subtracted_before_velocity(self,_):
        rows = run([chart(960+5*i) for i in range(8)])
        self.assertAlmostEqual(rows[-1].velocity[0],180.,delta=.01)
        self.assertAlmostEqual(rows[-1].velocity[1],0.,delta=.01)
        self.assertIsNone(run([self.start,chart(978)])[1].center)

    def test_stale_velocity_is_never_used_as_a_current_measurement(self):
        for samples in ([(120,0)]*4, [(120,0)]*7+[None], [(120,0)]*7+[(-80,0)],
                        [(200,0)]*7+[(0,0)]):
            self.assertIsNone(relative_speed(samples))

    def test_no_devices(self):
        for p in (0,"capture.mp4","/dev/video0","https://example.invalid/test.mov"):
            with patch("follow.cv.VideoCapture") as source,self.assertRaises(ValueError):
                try:
                    replay(Path(str(p)),0,0,18,START,0,300)
                finally:
                    source.assert_not_called()

    def test_time_anchor_mismatch_closes_video(self):
        with patch("follow.cv.VideoCapture") as source,patch.object(Path,"is_file",return_value=True):
            cap = source.return_value
            cap.set.return_value = True
            cap.get.side_effect = [0,100.,116.7]
            cap.read.side_effect = [(True,self.start),(True,chart(962))]
            with self.assertRaisesRegex(ValueError,"参照時刻"):
                replay(Path(__file__).with_suffix(".mp4"),0,0,1,START,150,167)
            cap.release.assert_called_once()


if __name__=="__main__":
    unittest.main()
