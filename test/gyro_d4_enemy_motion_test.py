"""Synthetic camera motion and conservative v22 fallback checks."""
from dataclasses import replace
from math import dist
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_follow import _forecast
from enemy_motion import GridMotion, _background, _refine, _velocity
from enemy_track import Observation


def row(x=500.,y=400.,identity=-1):
    return Observation(identity,(x-15,y-25,x+15,y+25),.2,(x,y),True,(x+5,y),
                       False,((x,y),),grid_checked=True,grid_followed=True)


def project(steps,*,times=(0,1,2,3,4),x=500.,background=None):
    dt = np.diff(times)
    path = [(t/60,x+dx,400.) for t,dx in zip(times,np.cumsum([0,*(dt*steps)]))]
    history = [(t,None) for t,_,_ in path]
    target = replace(row(path[-1][1]),prediction=_forecast(path))
    samples = steps if background is None else background
    with patch("enemy_motion._background",side_effect=[((s*d,0),.8) for d,s in zip(dt,samples)]):
        return target,_refine(target,path,history)


class MotionTest(unittest.TestCase):
    def test_measured_background_translation_and_blank(self):
        rng = np.random.default_rng(991)
        im = rng.integers(0,256,(1080,1920,3),dtype=np.uint8)
        self.assertIsNone(_background(np.zeros_like(im),im,640,400,60))
        moved = cv.warpAffine(im,np.float32([[1,0,-6],[0,1,4]]),(1920,1080))
        moved[370:430,610:670] = 0
        delta,ratio = _background(im,moved,640.,400.,60.)
        self.assertLess(dist(delta,(-6,4)),.35)
        self.assertGreater(ratio,.8)

    def test_no_evidence_and_mismatched_time_retain_exact_forecast(self):
        path = [(i/60,500.,400.) for i in range(5)]
        frames = [(t,None) for t,_,_ in path]
        item = row()
        for past in (frames[1:],[(.001,None)]+frames[1:]):
            with patch("enemy_motion._background") as fit:
                self.assertEqual(_refine(item,path,past)[:2],("missing",item.prediction))
                fit.assert_not_called()
        for why in (dict(return_value=None),dict(side_effect=cv.error())):
            with patch("enemy_motion._background",**why):
                self.assertEqual(_refine(item,path,frames)[:2],("missing",item.prediction))

    def test_no_update_on_steady_motion_or_inconsistent_background(self):
        for speed in (0.,2.,14.):
            r,(mode,p,_) = project([speed]*4)
            self.assertEqual((mode,p),("steady",r.prediction))
        r,(mode,p,_) = project([1.,2.,3.,4.],background=[0.,0.,0.,0.])
        self.assertEqual((mode,p),("unstable",r.prediction))

    def test_trend_requires_both_signals_and_is_bounded(self):
        r,(mode,p,_) = project([1.,3.,5.,7.])
        self.assertEqual(mode,"trend")
        self.assertAlmostEqual(dist(p,r.prediction),18.)
        r,(mode,p,_) = project([1.,1.5,2.,2.5],background=[1.]*4)
        self.assertEqual((mode,p),("steady",r.prediction))

    def test_irregular_pts_normalize_velocity(self):
        r,(mode,p,_) = project([3.]*4,times=(0.,.8,2.,3.4,4.))
        self.assertEqual(mode,"steady")
        self.assertAlmostEqual(p[0]-r.center[0],18.)
        r,(mode,p,_) = project([-4.,-4.,0.,0.],times=(0.,.7,2.1,3.,4.))
        self.assertEqual(mode,"brake")
        self.assertAlmostEqual(p[0]-r.center[0],-4.*2.1/4*.4*6)

    def test_fast_pan_uses_latest_velocity_only_on_turning_axis(self):
        v = np.array([[2.,10.],[3.,11.],[3.,12.],[-3.,13.]])
        mode,speed = _velocity(v,v-1,np.ones(4))
        self.assertEqual(mode,"fast")
        np.testing.assert_allclose(speed,[-3.,12.5])

    def test_braking_and_clamped_hold(self):
        r,(mode,p,_) = project([2.5,2.,1.5,1.])
        self.assertEqual((mode,p),("hold",r.center))
        r,(mode,p,_) = project([6.1,5.1,3.8,2.6])
        self.assertEqual(mode,"brake")
        self.assertAlmostEqual(dist(r.prediction,p),18.)
        self.assertNotEqual(p,r.center)

    def test_out_of_range_prediction_falls_back(self):
        r,(mode,p,_) = project([1.,3.,5.,7.],x=1854.)
        self.assertEqual((mode,p),("bounds",r.prediction))

    def test_duplicate_skip_and_discontinuity_drop_context(self):
        for index,t,duplicate in ((1,.016,True),(2,.032,False),(1,.040,False)):
            grid = GridMotion()
            follower = SimpleNamespace(runs=[SimpleNamespace(identity=-1,path=[])])
            grid.update(0,0.,None,object(),[row()],follower)
            self.assertIn(-1,grid.checks)
            grid.update(index,t,object(),object(),[],SimpleNamespace(runs=[]),duplicate=duplicate)
            self.assertEqual(len(grid.history),int(not duplicate))
            self.assertFalse(grid.checks)

    def test_previous_corrected_miss_warns_only_same_track(self):
        grid = GridMotion()
        a,b = row(),row(identity=-2)
        follower = SimpleNamespace(runs=[SimpleNamespace(identity=r.id,path=[]) for r in (a,b)])
        def refine(item,*args):
            pt = (523.,400.) if item.id==a.id and i==0 else item.prediction
            return "trend",pt,(0.,0.,.9,0.)
        with patch("enemy_motion._refine",side_effect=refine):
            for i in range(7):
                rows,audit = grid.update(i,i/60,object(),object(),[a,b],follower)
                self.assertEqual([r.caution for r in rows],[i==6,False])
                self.assertEqual(len(audit),2)
        self.assertFalse(a.caution)
        self.assertEqual(a.prediction,(505.,400.))
        self.assertEqual(grid.summary()["adjusted"],1)


if __name__=="__main__":
    unittest.main()
