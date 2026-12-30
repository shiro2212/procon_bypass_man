"""Synthetic frames, replay clock and simulated grants only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live
from balloon_track import create_trial, unique_box
from gyro_d4_scale_test import scene


POINT = (1010,540)
BOX = (*POINT,43,97,.93)
PICK = live.Click(0,POINT,True)


def sparse(background,x,y,count=4):
    # 28% yellow coverage and four distinct gaps. A fresh, unmodified
    # Trial rejects this image at height estimation without any mocks.
    image = background.copy()
    cv.ellipse(image,(x,y),(21,48),0,0,360,(22,186,202),-1)
    for i in range(count):
        cv.ellipse(image,(x,y-21+12*i),(11,4),0,0,360,(26,22,30),-1)
    return image


class BalloonTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gray = np.random.default_rng(20).integers(0,80,(1080,1920),dtype=np.uint8)
        cls.background = cv.cvtColor(gray,cv.COLOR_GRAY2BGR)

    def setUp(self):
        self.now = .010
        self.practice = Mock()
        self.practice.lobby.return_value = True
        self.practice.yellow = live.Practice.yellow
        self.detector = Mock(return_value=[BOX])
        self.trial = create_trial(self.practice,None,self.detector,clock=lambda:self.now)

    def frame(self,i,dx=2,dy=0,*,image=None):
        self.now = i/60+.010
        if image is None:
            image = sparse(self.background,POINT[0]+i*dx,POINT[1]+i*dy)
            image[0,0] = i  # Distinguish camera frames with a static target.
        return live.Frame(i,i/60,image,i/60+.005)

    def test_accepted_d4_path_does_not_call_model(self):
        frame = self.frame(0,image=scene("front",160,*POINT))
        self.assertEqual(self.trial.step(frame,PICK).status,"CHECK")
        self.assertFalse(self.trial.used_yolo)
        self.assertIsNone(self.trial.proposal)
        self.detector.assert_not_called()

    def test_sparse_body_only_on_rejection_and_only_once(self):
        frame = self.frame(0)
        ordinary = live.Trial(self.practice,live.Simulation(),clock=lambda:self.now)
        self.assertEqual(ordinary.step(frame,PICK).reason,"REJECTED")
        self.assertIs(type(self.trial.link),live.Simulation)
        self.assertEqual(self.trial.step(frame,PICK).status,"CHECK")
        self.assertTrue(self.trial.used_yolo)
        self.assertEqual(self.trial.proposal,BOX)
        for i in range(1,12):
            view = self.trial.step(self.frame(i))
        self.assertEqual(view.status,"HELD")
        self.assertIn(-60,self.trial.link.decisions)
        # A different distant body after loss cannot restart this selection.
        moved = sparse(self.background,1160,540)
        self.assertEqual(self.trial.step(self.frame(12,image=moved)).status,"STOP")
        self.assertTrue(self.trial.used_yolo)
        self.assertEqual(self.trial.step(self.frame(13)).status,"READY")
        self.detector.assert_called_once()

    def test_delayed_click_keeps_source_image_and_prehold_cutoff(self):
        first = self.frame(0)
        self.assertEqual(self.trial.step(first).status,"READY")
        self.assertEqual(self.trial.step(self.frame(1),PICK).status,"CHECK")
        self.assertIs(self.detector.call_args.args[0],first.image)
        self.assertEqual(self.detector.call_args.args[1],POINT)
        self.assertEqual(len(self.trial.preview.path),2)
        with patch.object(self.trial.link,"grant",wraps=self.trial.link.grant) as grant:
            for i in range(2,12):
                self.trial.step(self.frame(i))
            self.assertTrue(grant.called)
            self.assertEqual(grant.call_args.kwargs["clicked_at"],first.received)

    def test_no_ambiguous_far_or_malformed_candidate(self):
        for boxes in ([], [BOX,BOX], [BOX, (1000,533,59,113,.86)],
                      [(1100,540,43,97,.91)], [(*POINT,5,97,.9)], [(*POINT,43,12,.9)],
                      [(*POINT,43,97,0)], [(*POINT,43,97,1.1)], [(*POINT,43,97)],
                      [(*POINT,43,float("nan"),.8)], [BOX,None], None):
            with self.subTest(boxes=boxes):
                self.assertIsNone(unique_box(boxes,POINT))

    def test_box_without_height_or_stripes_cannot_initialize(self):
        for image,box in ((self.background,BOX),(sparse(self.background,*POINT,3),BOX),
                          (sparse(self.background,*POINT),(*POINT,58,129,.98))):
            self.detector.return_value = [box]
            view = self.trial.step(self.frame(0,image=image),PICK)
            self.assertEqual(view.reason,"REJECTED")
            self.assertEqual(self.trial.proposal,box)
            self.assertFalse(self.trial.used_yolo)
            self.assertFalse(self.trial.link.decisions)

    def test_purple_and_duplicate_objects_are_not_new_selections(self):
        purple = sparse(self.background,*POINT)
        purple[purple[:,:,1]==186] = (202,22,120)
        view = self.trial.step(self.frame(0,image=purple),PICK)
        self.assertEqual(view.reason,"REJECTED")
        self.detector.assert_not_called()
        duplicate = sparse(sparse(self.background,*POINT),POINT[0]+45,POINT[1])
        view = self.trial.step(self.frame(0,image=duplicate),PICK)
        self.assertEqual(view.reason,"REJECTED")
        self.assertFalse(self.trial.used_yolo)

    def test_lobby_shift_and_continuity_cannot_be_bypassed(self):
        self.practice.lobby.return_value = False
        self.assertEqual(self.trial.step(self.frame(0),PICK).reason,"LOBBY")
        self.practice.lobby.return_value = True
        click = live.Click(0,POINT,False)
        self.assertEqual(self.trial.step(self.frame(0),click).reason,"SELECT")
        self.trial.step(self.frame(0))
        self.assertEqual(self.trial.step(self.frame(2),PICK).reason,"GAP")
        for i in range(4):
            self.trial.step(self.frame(i))
        self.assertEqual(self.trial.step(self.frame(4),PICK).reason,"STALE")
        self.detector.assert_not_called()

    def test_inference_time_counts_against_frame_budget(self):
        def slow(image,point):
            self.now += .031  # 5 ms already consumed since receipt.
            return [BOX]
        self.detector.side_effect = slow
        self.assertEqual(self.trial.step(self.frame(0),PICK).reason,"STALE")
        self.assertFalse(self.trial.used_yolo)
        self.assertFalse(self.trial.link.decisions)

    def test_grants_still_require_fresh_healthy_frames(self):
        for healthy in (False,True):
            trial = create_trial(self.practice,None,self.detector,clock=lambda:self.now)
            for i in range(10):
                frame = self.frame(i)
                if i and healthy:
                    self.now = frame.received+.0351
                view = trial.step(frame,PICK if not i else None,healthy=lambda:healthy)
                if view.status=="STOP":
                    break
            self.assertEqual(view.reason,"STALE")
            self.assertFalse(trial.link.decisions)

    def test_static_and_vertical_never_grant(self):
        for dy in (0,2):
            trial = create_trial(self.practice,None,self.detector,clock=lambda:self.now)
            for i in range(16):
                view = trial.step(self.frame(i,0,dy),PICK if not i else None)
                self.assertEqual(view.status,"CHECK")
            self.assertFalse(trial.link.decisions)


if __name__=="__main__":
    unittest.main()
