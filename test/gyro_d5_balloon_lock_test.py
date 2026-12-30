"""Test the retry itself, including one-sided evidence, expiry and state reset."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import balloon_lock as lock
import live
from gyro_d4_scale_test import scene
from gyro_d5_balloon_track_test import BOX, PICK, POINT, sparse


class StripeConfirmation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(cv.setNumThreads,cv.getNumThreads())
        cv.setNumThreads(1)
        gray = np.random.default_rng(8).integers(0,60,(1080,1920),dtype=np.uint8)
        cls.background = cv.cvtColor(gray,cv.COLOR_GRAY2BGR)

    def setUp(self):
        self.detector = Mock(return_value=[BOX])
        self.practice = Mock(lobby=lambda image: True)
        self.practice.yellow = live.Practice.yellow
        self.run = lock.create_trial(self.practice,None,self.detector,clock=lambda:self.now)
        self.addCleanup(self.run.reset)

    def frame(self,i):
        self.now = i/60+.010
        image = sparse(self.background,POINT[0]+2*i,POINT[1])
        return live.Frame(i,i/60,image,i/60+.005)

    def prime(self):
        for i in range(7):
            view = self.run.step(self.frame(i),PICK if not i else None)
        self.assertTrue(self.run.used_yolo)
        self.assertEqual(view.status,"HELD")
        self.assertEqual(self.run.link.decisions,[0,0])

    def test_retry_preserves_measurement_and_never_moves_the_click(self):
        self.prime()
        original = self.run.guard.origin
        self.practice.yellow = Mock(side_effect=[False,True,True])
        view = self.run.step(self.frame(7))
        self.assertEqual(view.status,"HELD")
        self.assertIs(self.run.guard.origin,original)
        x,y = view.center
        self.assertEqual([c.args[1] for c in self.practice.yellow.call_args_list],
                         [(x,y),(x,y-.5),(x,y+.5)])
        self.assertTrue(all(c.args[2]==view.height for c in self.practice.yellow.call_args_list))
        self.assertEqual(self.run.events,[dict(frame=7,kind="stripe_confirmation")])
        self.assertNotEqual(self.run.link.decisions[-1],0)
        self.detector.assert_called_once()
        self.run.reset()
        self.assertIsNone(self.run.guard.previous)
        self.assertIsNone(self.run.guard.origin)
        self.practice.yellow = live.Practice.yellow
        self.assertEqual(self.run.step(self.frame(0),PICK).status,"CHECK")
        self.assertEqual(self.run.events,[])
        self.assertIsNot(self.run.guard.origin,original)

    def test_one_sided_evidence_never_grants(self):
        self.prime()
        self.practice.yellow = Mock(side_effect=[False,True,False])
        view = self.run.step(self.frame(7))
        self.assertEqual((view.status,view.reason),("STOP","TARGET"))
        self.assertEqual(self.run.link.decisions,[0,0])
        self.assertFalse(self.run.events)

    def test_initial_rejection_cannot_use_retry(self):
        self.practice.yellow = Mock(side_effect=[False,True,True])
        view = self.run.step(self.frame(0),PICK)
        self.assertEqual(view.status,"STOP")
        self.practice.yellow.assert_called_once()
        self.assertFalse(self.run.events)

    def test_non_yolo_path_cannot_retry(self):
        def normal(i):
            self.now = i/60+.010
            image = scene("front",160,POINT[0]+i*2,POINT[1])
            return live.Frame(i,i/60,image,i/60+.005)
        self.assertEqual(self.run.step(normal(0),PICK).status,"CHECK")
        self.practice.yellow = Mock(side_effect=[False,True,True])
        view = self.run.step(normal(1))
        self.assertEqual(view.status,"STOP")
        self.detector.assert_not_called()
        self.practice.yellow.assert_called_once()

    def test_appearance_mismatch_stops(self):
        self.prime()
        self.run.guard.origin = np.zeros_like(self.run.guard.origin)
        self.practice.yellow = Mock(side_effect=[False,True,True])
        self.assertEqual(self.run.step(self.frame(7)).status,"STOP")
        self.assertFalse(self.run.events)
        self.assertEqual(self.run.link.decisions,[0,0])

    def test_large_residual_cannot_pass_by_high_score(self):
        for values in [[(.99,5,0),(.99,0,0),(.99,0,0)],
                       [(.99,0,0),(.99,2,0),(.99,2,0)],
                       [(.99,0,0),(.99,1,0),(.5,-1,0)]]:
            with patch.object(lock,"_alignment",side_effect=values):
                self.assertFalse(lock._consistent(None,None,None))

    def test_expiry_during_confirmation_does_not_grant(self):
        self.prime()
        frame = self.frame(7)
        self.practice.yellow = Mock(side_effect=[False,True,True])
        def expired(*patches):
            self.now = frame.received+.0351
            return True
        with patch.object(lock,"_consistent",side_effect=expired) as match:
            self.assertEqual(self.run.step(frame).status,"STOP")
            match.assert_called_once()
        self.assertFalse(self.run.events)
        self.assertEqual(self.run.link.decisions,[0,0])


if __name__=="__main__":
    unittest.main()
