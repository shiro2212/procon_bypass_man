"""Synthetic edge fits, bounded selection and identity checks. No device I/O."""
from dataclasses import replace
from math import hypot
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from geometry import align, bounded
from selection import Detection
from click_lock import History, Lock, choose, same_axes


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.a = np.full((1080,1920,3),50,np.uint8)
        self.b = Detection(996.,540.,69.,100.,.85)

    def test_two_flanks_converge_from_both_sides_without_mutation(self):
        for h in (60,100,160,280,330):
            self.a[:] = 50
            xy = [(-.20,-.5),(.20,-.5),(.34,.5),(-.34,.5)]
            cv.fillConvexPoly(self.a,np.int32([[960+h*u,540+h*v] for u,v in xy]),(12,228,242))
            before = self.a.copy()
            for sign in (-1,1):
                b = Detection(960+sign*h*.06,539.,.69*h,h,.85)
                fit = align(self.a,b)
                self.assertLess(abs(fit.x-960),1.1)
                self.assertTrue(0<=fit.y-b.y<=3.)
                self.assertEqual(replace(fit,x=b.x,y=b.y),b)
                self.assertTrue(np.array_equal(before,self.a))

    def test_no_edges_invalid_or_partial(self):
        self.assertIs(align(self.a,self.b),self.b)
        self.a[:,985:] = 210
        self.assertIs(align(self.a,self.b),self.b)
        edge = replace(self.b,x=10)
        self.assertIs(align(self.a,edge),edge)
        for img in (None,self.a[:,:,0],self.a[:900],self.a.astype(np.int16)):
            with self.assertRaises(ValueError):
                align(img,self.b)
        for height in (59,331,float("nan")):
            with self.assertRaises(ValueError):
                align(self.a,replace(self.b,h=height))

    def test_discard_outliers_and_bound_radial_shift(self):
        b = self.b
        for x in (b.x,float("nan"),b.x+8.1,b.x-10):
            self.assertIsNone(bounded(b,replace(b,x=x)))
        c = bounded(b,replace(b,x=b.x+4,y=b.y+3))
        self.assertAlmostEqual(hypot(c.x-b.x,c.y-b.y),4)
        self.assertTrue(same_axes((30,0),(34,0)))
        for target in (None, (30,), (31,8), (-31,0), (0,0)):
            self.assertFalse(same_axes((30,0),target))

    def series(self,original,fitted):
        h = History(edges=True)
        with patch("click_lock.find",side_effect=[[b] for b in original]), \
                patch("click_lock._fit",side_effect=fitted):
            for i in range(5):
                self.a[120,80] = i
                boxes = h.feed(i/60,self.a)
                if i<4:
                    self.assertIsNone(choose(boxes,(996,540)))
        return boxes

    def test_require_both_histories_and_do_not_enable_previously_blocked_center(self):
        b = self.b
        q = replace(b,x=999)
        w = replace(b,x=993)
        for raw,fit in (([b]*5,[q,q,None,q,q]),([b]*5,[q,w,q,w,q]),([q,w,q,w,q],[b]*5),
                        ([replace(b,x=1021)]*5,[replace(b,x=1018)]*5),
                        ([replace(b,x=964)]*5,[replace(b,x=967)]*5)):
            self.assertNotEqual(self.series(raw,fit)[0].state,"PICK")

    def test_click_requires_both_boxes_and_both_verifications(self):
        b = self.b
        q = replace(b,x=999)
        boxes = self.series([b]*5,[q]*5)
        pick = choose(boxes,(996,540))
        self.assertEqual((pick.box,pick.original),(q,b))
        for x in (962,1032):
            self.assertIsNone(choose(boxes,(x,540)))
        frame = SimpleNamespace(received=1.)
        lock = Lock(pick,(996,540),self.a,SimpleNamespace(bgr_for=lambda t:self.a))
        with patch("click_lock.find",return_value=[b]),patch("click_lock._fit",return_value=q):
            lock(frame,(0,0),"WAIT",None)
            self.assertEqual(lock.samples[-1],(1.,39,0.))
        for raw,fit in ((q,q),(b,b),(b,None)):
            with patch("click_lock.find",return_value=[raw]),patch("click_lock._fit",return_value=fit):
                with self.assertRaises(ValueError):
                    lock(frame,(0,0),"WAIT",None)


if __name__ == "__main__":
    cv.setNumThreads(2)
    unittest.main()
