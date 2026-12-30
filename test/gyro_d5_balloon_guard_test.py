"""End-to-end loss and false-lock controls on synthetic pixels and a fake clock."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import balloon_lock
import balloon_track
import live
from gyro_d5_balloon_track_test import BOX, PICK, POINT, sparse


class LockGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv.setNumThreads,cv.getNumThreads())
        cv.setNumThreads(1)
        gray = np.random.default_rng(20).integers(0,80,(1080,1920),dtype=np.uint8)
        cls.background = cv.cvtColor(gray,cv.COLOR_GRAY2BGR)

    def setUp(self):
        self.practice = Mock()
        self.practice.lobby.return_value = True
        self.practice.yellow = live.Practice.yellow
        self.detector = Mock()

    def trial(self,implementation=balloon_lock):
        trial = implementation.create_trial(self.practice,None,self.detector,clock=lambda:self.now)
        self.assertIs(type(trial.link),live.Simulation)
        self.addCleanup(trial.reset)
        return trial

    def frame(self,i,dx=2,dy=0):
        x,y = POINT[0]+i*dx,POINT[1]+i*dy
        image = sparse(self.background,x,y)
        image[0,0] = i
        self.now = i/60+.010
        # This plausible proposal survives even when we remove the actual target.
        self.detector.return_value = [(x,y,*BOX[2:])]
        return live.Frame(i,i/60,image,i/60+.005)

    def following(self):
        trial = self.trial()
        for i in range(8):
            frame = self.frame(i)
            view = trial.step(frame,PICK if not i else None)
        self.assertTrue(trial.used_yolo)
        self.assertEqual(view.status,"HELD")
        self.assertTrue(any(trial.link.decisions))
        return trial,frame

    def assert_stopped(self,trial,frame,reason=None,**kwargs):
        before = trial.link.decisions.copy()
        result = trial.step(frame,**kwargs)
        self.assertEqual(result.status,"STOP")
        if reason:
            self.assertEqual(result.reason,reason)
        self.assertIsNone(result.center)
        self.assertEqual(trial.delta,0)
        self.assertFalse(trial.preview.tracking)
        # A subsequent clear view of the original target cannot silently re-arm.
        calls = self.detector.call_count
        self.practice.lobby.return_value = True
        self.assertEqual(trial.step(self.frame(frame.index+1)).status,"READY")
        self.assertEqual(self.detector.call_count,calls)
        self.assertEqual(trial.link.decisions,before)

    def test_no_recovery_on_failed_initial_click(self):
        for kind in ("empty","duplicate","no_pixels","three_bands"):
            for implementation in (balloon_track,balloon_lock):
                with self.subTest(kind=kind,version=implementation.__name__):
                    trial = self.trial(implementation)
                    frame = self.frame(0)
                    if kind=="empty":
                        self.detector.return_value = []
                    elif kind=="duplicate":
                        self.detector.return_value = [BOX,BOX]
                    elif kind=="no_pixels":
                        frame = replace(frame,image=self.background)
                    else:
                        frame = replace(frame,image=sparse(self.background,*POINT,count=3))
                    self.assertEqual(trial.step(frame,PICK).reason,"REJECTED")
                    self.assertFalse(trial.used_yolo)
                    self.assertEqual(trial.step(self.frame(1)).status,"READY")
                    self.assertFalse(trial.link.decisions)

    def test_no_grant_for_static_or_vertical_body(self):
        for dy in (0,2):
            with self.subTest(dy=dy):
                trial = self.trial()
                for i in range(16):
                    view = trial.step(self.frame(i,0,dy),PICK if not i else None)
                    self.assertEqual(view.status,"CHECK")
                self.assertTrue(trial.used_yolo)
                self.assertFalse(trial.link.decisions)

    def test_no_hallucinated_or_neighbor_lock_after_loss(self):
        for kind in ("gone","purple","overlap","neighbor"):
            with self.subTest(kind=kind):
                trial,_ = self.following()
                frame = self.frame(8)
                if kind=="gone":
                    frame = replace(frame,image=self.background)
                elif kind=="purple":
                    frame.image[frame.image[:,:,1]==186] = (202,22,120)
                elif kind=="overlap":
                    x,y = POINT[0]+16,POINT[1]
                    frame = replace(frame,image=sparse(frame.image,x+15,y))
                    self.detector.return_value.append((x+15,y,*BOX[2:]))
                else:
                    # A second identical body just over one body-width away.
                    x,y = POINT[0]+16+48,POINT[1]
                    frame = replace(frame,image=sparse(self.background,x,y))
                    self.detector.return_value = [(x,y,*BOX[2:])]
                self.assert_stopped(trial,frame)

    def test_bad_capture_or_lobby_cannot_be_bridged(self):
        for kind,reason in (("repeat","FROZEN"),("drop","GAP"),("gap","GAP"),("lobby","LOBBY")):
            with self.subTest(kind=kind):
                trial,last = self.following()
                frame = self.frame(8)
                if kind=="repeat":
                    frame = replace(frame,image=last.image.copy())
                elif kind=="drop":
                    frame = replace(frame,drops=1)
                elif kind=="gap":
                    frame = self.frame(9)
                else:
                    self.practice.lobby.return_value = False
                self.assert_stopped(trial,frame,reason)

    def test_no_grant_after_deadline_or_health_failure(self):
        for healthy in (True,False):
            with self.subTest(healthy=healthy):
                trial,_ = self.following()
                frame = self.frame(8)
                if healthy:
                    self.now = frame.received+.0351
                self.assert_stopped(trial,frame,"STALE",healthy=lambda:healthy)


if __name__=="__main__":
    unittest.main()
