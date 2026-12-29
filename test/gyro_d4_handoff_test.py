"""Recordings only in the CLI. Test both selectors with deterministic observations."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
import handoff
from selection import Detection
from gyro_d4_scale_test import scene


def detection(x=960,h=160):
    return Detection(x,540,.69*h,h,.95)


def window(step=0):
    result = []
    for i in range(13):
        image = scene("front",160,960+step*i,540)
        image[0,0] = i
        result.append((i/60,image))
    return result


class HandoffTest(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(1)
        self.align = patch("handoff.align",side_effect=lambda image,box:box)
        self.align.start()
        self.addCleanup(self.align.stop)

    def test_initial_center_uses_measured_ends_and_a_bounded_axis(self):
        image = scene("front",160,960,540)
        raw = replace(detection(966),y=543)
        aligned = replace(raw,x=970,y=546)
        x,y = handoff.proposal_center(image,raw,aligned)
        self.assertAlmostEqual(x,963,delta=.5)
        self.assertEqual(y,540)
        # A stripe center above the midpoint may come from a downward view.
        # Retain the flank estimate only if it is close to the stripes.
        high = replace(detection(),y=533)
        for flank,expected in ((963,963),(948,960)):
            fitted = replace(high,x=flank,y=536)
            self.assertEqual(handoff.proposal_center(image,high,fitted),(expected,540))

    def test_small_or_unmeasured_proposal_keeps_the_original_fit(self):
        image = scene("front",160,960,540)
        with patch("outline.extent",return_value=None) as ends:
            for h in (90,160):
                self.assertEqual(handoff.proposal_center(image,detection(h=h),
                                                         detection(950,h)),(950,540))
            ends.assert_called_once()

    def test_ambiguous_outline_or_large_correction_never_starts_a_track(self):
        samples = window()
        boxes = [[detection()]]*13
        with patch("handoff._track") as track:
            with patch("handoff.align",return_value=detection(970)),patch(
                    "outline._components",return_value=[object(),object()]):
                self.assertFalse(handoff._moving(samples,0,boxes[0][0],boxes))
            with patch("handoff.proposal_center",return_value=(985,540)):
                self.assertFalse(handoff._moving(samples,0,boxes[0][0],boxes))
            track.assert_not_called()

    def test_static_lock_hands_over_once_after_five_frames(self):
        with patch("observe.detect",return_value=[detection()]):
            result = handoff.trial(window(),30)
        self.assertTrue(result.locked)
        for rows in (result.stationary,result.moving):
            self.assertEqual([r.frame for r in rows],list(range(34,43)))
            self.assertIsNotNone(rows[-1].center)

    def test_motion_branch_is_separate_and_never_backdates(self):
        samples = window(4)
        with patch("observe.detect",side_effect=[[detection(960+4*i)] for i in range(13)]):
            result = handoff.trial(samples,0)
        self.assertFalse(result.locked)
        self.assertFalse(result.stationary)
        self.assertEqual(result.moving[0].frame,4)
        self.assertAlmostEqual(result.moving[-1].center[0],1008,delta=2)
        for x,match in ((960,1),(1200,0)):
            scores = handoff.Scores()
            scores.record(result,0,{i:[x+4*i,540] for i in range(0,13,3)})
            self.assertEqual((scores.chosen,scores.close,scores.known),(match,3*match,3*match))
            self.assertEqual(scores.chosen_complete,match)
            self.assertEqual((scores.confirmed,scores.complete),(1,1))

    def test_tie_or_larger_competing_box_vetoes_confirmation(self):
        samples = window(1)
        for i,other in ((0,detection(961)),(1,detection(1021,200))):
            boxes = [[detection(960+k)] for k in range(13)]
            boxes[i].append(other)
            with patch("observe.detect",side_effect=boxes):
                result = handoff.trial(samples,0)
            self.assertFalse(result.stationary)
            self.assertFalse(result.moving)

    def test_no_confirmation_without_an_independent_detection(self):
        with patch("observe.detect",side_effect=[[detection()]]+[[]]*4+[[detection()]]*8):
            result = handoff.trial(window(),0)
        self.assertFalse(result.moving)
        scores = handoff.Scores()
        scores.record(result,0,{i:[960,540] for i in range(0,13,3)})
        self.assertEqual((scores.chosen,scores.known,scores.close),(1,3,0))

    def test_invalid_clock_and_repeated_samples_block_both(self):
        for failure in ("clock","still"):
            samples = window()
            if failure=="clock":
                samples[2] = (samples[1][0],samples[2][1])
            else:
                for i,(_,image) in enumerate(samples):
                    image[0,0] = 0
                    image[1,1] = i
            with patch("observe.detect",return_value=[detection()]):
                result = handoff.trial(samples,0)
            self.assertFalse(result.moving)
            self.assertFalse(result.stationary)

    def test_freeze_after_lock_is_terminal_for_both(self):
        samples = window()
        for i in (6,7):
            samples[i][1][0,0] = 5
            samples[i][1][1,1] = i
        with patch("observe.detect",return_value=[detection()]):
            result = handoff.trial(samples,0)
        self.assertTrue(result.locked)
        for rows in (result.moving,result.stationary):
            self.assertEqual(rows[-1].frame,6)
        scores = handoff.Scores()
        scores.record(result,0,{i:[960,540] for i in range(0,13,3)})
        self.assertEqual((scores.complete,scores.stationary_done,scores.known,scores.close),(0,0,3,1))
        self.assertEqual((scores.chosen_confirmed,scores.chosen_complete),(1,0))

    def test_scoring_never_skips_a_trial_due_to_hidden_start(self):
        samples = window()
        truth = {i:None for i in range(0,25,3)}
        with patch("observe.detect",return_value=[detection()]):
            scores = handoff.sweep(iter(samples+samples[1:]),0,truth)
        self.assertEqual((scores.trials,scores.candidates,scores.visible,scores.known),(2,2,0,0))

    def test_rejected_initialization_does_not_retry_a_different_box(self):
        boxes = [detection(650),detection(1200)]
        with patch("observe.detect",return_value=boxes),patch(
                "handoff.observe",wraps=handoff.observe) as track:
            result = handoff.trial(window(),0)
        self.assertTrue(result.locked)
        self.assertFalse(result.stationary)
        self.assertFalse(result.moving)
        self.assertEqual([args.args[-1].x for args in track.call_args_list],[1200,1200])


if __name__=="__main__":
    unittest.main()
