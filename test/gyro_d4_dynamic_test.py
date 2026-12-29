"""Synthetic verified shelf, close decoys, reversals and stale-video checks."""
from dataclasses import replace
from math import dist
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from appearance import Target
from follow import Row, Seed, observe
from forecast import damped, shelf_forecasts
from outline import confirm
from shadow import trace
from shelf import Shelf


def marker(x=960,offset=0,count=4):
    img = np.full((1080,1920,3),70,np.uint8)
    cv.ellipse(img,(x,390),(24,40),0,0,360,(12,183,198),-1)
    for i in range(count):
        cv.ellipse(img,(x+offset,370+9*i),(11,2),0,0,360,(35,22,23),-1)
    img[433:442,:] = 14
    img[440:485,885:894] = 12
    return img


def series(velocities):
    rows = [Row(0,0.,(960.,375.))]
    for i,v in enumerate(velocities,1):
        x = rows[-1].center[0]+v/60
        rows.append(Row(i,i/60,(x,375.),(0.,0.),(v,0.),(v,0.),shelf=True))
    return rows


class DynamicTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.seed = Seed(960,390,80)

    def test_stripes_require_all_four_enclosed_bands_and_proximity(self):
        ref = Target(marker(),self.seed)
        p = confirm(marker(963,3),(960,390),ref)
        self.assertLess(dist(p,(963,390)),2)
        for im in [marker(960,count=3),marker(978),marker(960,count=0)]:
            self.assertIsNone(confirm(im,(960,390),ref))

    def test_no_relock_after_loss_even_with_shelf(self):
        frames = [marker(960+i) for i in range(8)]
        frames[5] = np.zeros_like(frames[0])
        rows = list(observe(((j/60,f) for j,f in enumerate(frames)),0,self.seed))
        self.assertTrue(rows[4].shelf)
        self.assertTrue(all(r.center is None for r in rows[5:]))

    def test_reject_disagreement_between_supports(self):
        frame = marker()
        frame[440:485,1014:1023] = 12
        ref = Shelf(frame,self.seed)
        shifted = marker()
        shifted[440:485,1030:1039] = 12
        ref.step(shifted,(960,390))
        self.assertTrue(ref.disagreement)

    def test_missing_reference_resets_prediction(self):
        rows = series([120]*21)
        rows[10] = replace(rows[10],shelf=False)
        out = dict(shelf_forecasts(rows,.1))
        self.assertIn(9,out)
        self.assertTrue(all(k not in out for k in range(10,18)))
        self.assertIn(18,out)

    def test_future_labels_cannot_enter_reversal_prediction(self):
        rows = series([-180]*8+[0]*10+[180]*7)
        pred = dict(shelf_forecasts(rows,.1))
        self.assertEqual(pred[17],rows[17].center)
        self.assertGreater(pred[21][0],rows[21].center[0])
        self.assertLess(pred[21][0]-rows[21].center[0],18)
        rows[22] = replace(rows[22],pts=2.0)
        before_gap = dict(shelf_forecasts(rows,.1))
        self.assertEqual(before_gap[21],pred[21])
        self.assertEqual(max(before_gap),21)

    def test_damped_projection_uses_only_the_last_five(self):
        path = [(i/60,600+i*3,411.) for i in range(10)]
        p = damped(path,.1)
        self.assertEqual(p,damped(path[-5:],.1))
        self.assertTrue(627<p[0]<645)
        self.assertAlmostEqual(p[1],411.)
        for bad in [path[:4],path[:-2]+path[-1:]]:
            self.assertIsNone(damped(bad,.1))

    def test_no_duplicate_budget_or_late_restarts(self):
        rows = series([120]*30)
        rows[13] = replace(rows[13],center=None,stop="喪失")
        for method in ("短期減衰","直近5枚"):
            steps = trace(rows,method)
            self.assertLessEqual(abs(steps[6].change),12)
            self.assertTrue(all(steps[k].change is None for k in range(13,31)))
            self.assertEqual(steps[18].x,steps[30].x)


if __name__=="__main__":
    unittest.main()
