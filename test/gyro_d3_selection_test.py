"""Generated frame coordinates only. No camera, image files, or controller."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from selection import Detection, Selector

A = Detection(992, 511, 40, 52, .8)
B = Detection(753, 410, 56, 68, .98)


class SelectionTest(unittest.TestCase):
    def lock(self, s, target=A, start=0):
        for i in range(5):
            r = s.update((start+i)/s.fps, [target])
            self.assertEqual(r.count, i+1)
            if i < 4:
                self.assertEqual((r.state, r.target), ("confirm", None))
        self.assertEqual((r.state, r.target), ("locked", target))

    def test_center_priority_then_identity_survives_order_and_score_changes(self):
        s = Selector()
        self.assertEqual(s.update(0, []).state, "search")
        jitter = [0, -1, 1, 0, 0]
        for i, px in enumerate(jitter, 1):
            objects = [B, replace(A, x=A.x+px)]
            r = s.update(i/60, objects if i%2 else objects[::-1])
        self.assertEqual(r.target, A)
        closer = replace(B, x=960, y=540)
        for i in range(6, 106):
            r = s.update(i/60, [closer, replace(A, score=.72)])
            self.assertEqual((r.target.x,r.target.y,r.target.score), (A.x,A.y,.72))
        # The closer object must never inherit a missing identity.
        r = s.update(106/60, [closer])
        self.assertEqual((r.reason, r.target), ("lost", None))
        self.assertEqual(s.update(107/60, [A, closer]), r)
        s.reset()
        self.lock(s, closer, start=108)

    def test_equal_distances_and_overlapping_centers_are_ambiguous(self):
        for other in (replace(A,x=928), replace(A,x=980,y=535), replace(A,x=995)):
            for ordered in ([A,other],[other,A]):
                s=Selector()
                result=s.update(0,ordered)
                self.assertEqual((result.state,result.reason,result.target),("blocked","ambiguous",None))
        s=Selector()
        self.lock(s)
        self.assertEqual(s.update(5/60,[A,replace(A,x=1005)]).reason,"ambiguous")

    def test_motion_does_not_walk_the_anchor(self):
        s=Selector()
        for i in range(5):
            r=s.update(i/60,[replace(A,x=A.x+i)])
            self.assertIsNone(r.target)
        self.assertEqual(r.reason,"motion")
        self.assertEqual(s.update(5/60,[A]),r)
        s.reset()
        self.lock(s,start=6)
        self.assertEqual(s.update(11/60,[replace(A,w=28)]).reason,"size")

    def test_low_score_and_loss_during_confirmation(self):
        s=Selector()
        weak=replace(A,score=.699)
        self.assertEqual(s.update(0,[weak]).state,"search")
        self.assertEqual(s.update(1/60,[A]).state,"confirm")
        r=s.update(2/60,[weak,B])
        self.assertEqual((r.state,r.reason,r.target),("blocked","low_score",None))
        self.assertEqual(s.update(3/60,[A]),r)
        s.reset()
        self.lock(s,start=4)
        self.assertEqual(s.update(9/60,[]).reason,"lost")

    def test_resolution_and_rate(self):
        self.lock(Selector(1280,720,fps=30),Detection(50,72,40,52,.70))
        s=Selector(1280,720,fps=120)
        center=replace(A,x=640,y=360)
        for i in range(9):
            r=s.update(i/120,[B,center])
            self.assertEqual(r.target, None if i<8 else center)

    def test_late_replayed_or_unordered_frames_require_explicit_reset(self):
        for stamp in (float("nan"),float("inf"),"1",True,None,-1,3/60,4/60,4/60+.001,6/60):
            s=Selector()
            self.lock(s)
            r=s.update(stamp,[A])
            self.assertEqual((r.state,r.reason,r.target),("blocked","time",None))
            self.assertEqual(s.update(7/60,[A]),r)
            s.reset()
            self.assertEqual(s.update(7/60,[A]).reason,"time")
            s.reset()
            self.lock(s,B,start=600)

    def test_malformed_detector_input_fails_closed(self):
        for k,v in (("x",-1),("x",1920),("y",1080),("y",float("nan")),
                    ("w",0),("h",float("inf")),("w",True),("h",None),
                    ("score",1.01),("score",-.001),("score",10**500)):
            s=Selector()
            r=s.update(0,[A,replace(B,**{k:v})])
            self.assertEqual((r.state,r.reason,r.target),("blocked","invalid",None))
        self.assertEqual(Selector().update(0,None).reason,"invalid")
        for kw in (dict(width=-1), dict(height=0), dict(min_score=0), dict(fps=float("nan"))):
            with self.assertRaises(ValueError):
                Selector(**kw)


if __name__ == "__main__":
    unittest.main()
