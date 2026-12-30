"""Offline D5 visual interlocks. No capture device or recorded pixels."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

examples = Path(__file__).resolve().parents[1]/"examples"
sys.path[:0] = [str(examples/"gyro_d5"),str(examples/"gyro_d4")]
from gyro_d4_scale_test import scene
import practice
from practice import Practice


def lobby_image():
    frame = np.zeros((1080,1920,3),np.uint8)
    for y,x,label in [(962,1730,"menu"),(1038,1686,"option")]:
        cv.putText(frame,label,(x,y),cv.FONT_HERSHEY_SIMPLEX,.8,(230,230,230),2)
    return frame


def source(frame):
    yield 344.887,frame


class PracticeTest(unittest.TestCase):
    def test_wrong_recording_cannot_become_a_reference(self):
        with patch("practice.recording",return_value=source(lobby_image())):
            with self.assertRaises(ValueError):
                Practice(Path("unrelated.mp4"))

    def test_must_see_both_labels_at_fixed_positions_on_every_frame(self):
        frame = lobby_image()
        digests = tuple(sha256(t.tobytes()).hexdigest() for t in practice._labels(frame))
        with patch("practice.recording",return_value=source(frame)), patch("practice._LABELS",digests):
            gate = Practice(Path("trial.mp4"))
        self.assertTrue(gate.lobby(frame))
        for y in (932,1004):
            covered = frame.copy()
            covered[y:y+48] = 0
            self.assertFalse(gate.lobby(covered))
        self.assertFalse(gate.lobby(frame//4))
        self.assertFalse(gate.lobby(np.roll(frame,15,axis=1)))
        self.assertFalse(gate.lobby(frame[::2,::2]))
        self.assertFalse(gate.lobby(None))

    def test_track_only_a_yellow_four_band_body(self):
        for h in (64,145,220,320):
            for n in (0,3,4,5):
                frame = scene("front",h,960,540,n)
                self.assertEqual(Practice.yellow(frame,(960,540),h),n==4)
        frame = scene("front",160,960,540)
        tile = frame[440:640,880:1040]
        body = tile[:,:,1]==186
        for color in ((74,8,46),(25,210,80),(20,80,225),(130,130,130)):
            tile[body] = color
            self.assertFalse(Practice.yellow(frame,(960,540),160))

    def test_ambiguous_or_covered_target_cannot_be_used(self):
        frame = scene("front",160,960,540)
        frame[:,1008:] = scene("front",160,1056,540)[:,1008:]
        self.assertFalse(Practice.yellow(frame,(960,540),160))
        frame = scene("front",160,960,540)
        frame[478:558,920:1000] = 0
        self.assertFalse(Practice.yellow(frame,(960,540),160))

    def test_bounds(self):
        frame = scene("front",160,960,540)
        for center,h in [(None,160),((960,540),None),((960,540),float("nan")),
                         ((960,540),450),((40,540),160),((960,1010),160)]:
            self.assertFalse(Practice.yellow(frame,center,h))
        self.assertFalse(Practice.yellow(frame.astype(np.float32),(960,540),160))


if __name__=="__main__":
    unittest.main()
