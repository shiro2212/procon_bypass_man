"""Synthetic HighGUI event queue. No camera, real window, SSH or controller."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import balloon_click as click
from click_lock import Candidate
from selection import Detection


def target(x, y=540, state="PICK"):
    return Candidate(Detection(x,y,64.,105.,.95),state,
                     (round(x)-960,y-540) if state=="PICK" else ())


class RepeatSafety(unittest.TestCase):
    def setUp(self):
        self.window = click.Window()
        self.frame = np.zeros((1080,1920,3),np.uint8)
        self.left, self.right = target(924),target(996)

    def draw(self, boxes, x=None, ready=True):
        # A user can press on the previous image while the next one is
        # being processed. HighGUI delivers that event during waitKey.
        def deliver():
            if x is not None:
                self.window._mouse(cv.EVENT_LBUTTONDOWN,2*(x-click.LEFT),
                                   click.view.TOP+2*(540-click.UPPER),0,None)
        with patch.object(cv,"imshow"),patch.object(self.window,"show",side_effect=deliver):
            return self.window.picker(self.frame,boxes,ready)

    def test_click_on_newly_eligible_target_requires_a_new_press(self):
        # A second blue box keeps the picker active across this change.
        self.draw([self.left,replace(self.right,state="WAIT",command_target=())])
        self.assertIsNone(self.draw([self.left,self.right],996))
        self.assertIsNone(self.draw([self.left,self.right]))
        self.assertEqual(self.draw([self.left,self.right],996),(self.right,(996,540)))

    def test_overlap_cannot_resolve_a_previous_click_after_the_other_box_leaves(self):
        self.draw([self.left,self.right,target(1040,state="WAIT")])
        self.assertIsNone(self.draw([self.left,self.right],1016))

    def test_click_does_not_transfer_to_another_center(self):
        self.draw([self.left,self.right])
        self.assertIsNone(self.draw([self.left,target(1016)],1006))

    def test_different_input_axes_or_original_center_require_reselection(self):
        self.draw([self.left,self.right])
        new_axis = replace(self.right,command_target=(36,8))
        self.assertIsNone(self.draw([self.left,new_axis],996))
        self.draw([self.left,replace(self.right,original=target(993).box)])
        self.assertIsNone(self.draw([self.left,replace(self.right,original=target(999).box)],996))

    def test_minor_jitter_selects_the_latest_observation(self):
        self.draw([self.left,self.right])
        updated = target(997)
        self.assertEqual(self.draw([self.left,updated],996),(updated,(996,540)))

    def test_no_carry_over_on_disarm_or_first_frame_after_release(self):
        self.draw([self.right])
        self.assertIsNone(self.draw([],996,ready=False))
        self.assertIsNone(self.draw([self.right],996))
        self.assertIsNone(self.draw([self.right]))
        self.assertEqual(self.draw([self.right],996),(self.right,(996,540)))


if __name__ == "__main__":
    cv.setNumThreads(2)
    unittest.main()
