"""Offline checks for the D3 image and playback path. No game assets."""
import sys
from pathlib import Path
from unittest.mock import patch
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import observe
from balloon import detect
from selection import Detection
from side_probe import side_candidates


def pattern():
    # Abstract yellow test card with four regular, horizontal dark bars.
    a = np.full((1080,1920,3),46,np.uint8)
    a[466:568,960:1020] = (30,145,160)
    for y in (498,510,522,534):
        a[y-3:y+3,978:1002] = (25,25,25)
    return a


class ImageTest(unittest.TestCase):
    def test_test_card(self):
        a = pattern()
        boxes = detect(a)
        self.assertEqual(len(boxes),1)
        self.assertAlmostEqual(boxes[0].x,990,delta=10)
        self.assertAlmostEqual(boxes[0].y,520,delta=3)
        a[531:537,978:1002] = (30,145,160)
        self.assertEqual(detect(a),[])

    def test_absence_and_shape_errors(self):
        a = np.zeros((1080,1920,3),np.uint8)
        self.assertFalse(detect(a))
        self.assertFalse(list(side_candidates(a,[])))
        for bad in (a[:,:,0],a[:240],a.astype(float),None):
            with self.assertRaises(ValueError):
                detect(bad)

    def test_locked_once_then_loss(self):
        o = observe.Observer(1920,1080,60)
        a = pattern()
        for i in range(5):
            a[0,0] = i
            boxes,choice,point = o.step(a,i/60)
            if i < 4:
                self.assertIsNone(point)
        self.assertEqual(choice.state,"locked")
        self.assertEqual(point["d2"],"in_range")
        self.assertEqual(observe.overlay(a,boxes,choice,point).shape,(540,960,3))
        self.assertEqual(o.step(a*0,5/60)[1].state,"blocked")
        self.assertIsNone(o.step(a,6/60)[2])

    def test_stalled_picture(self):
        o = observe.Observer(1920,1080,60)
        a = pattern()
        for i in range(3):
            _,choice,point = o.step(a,i/60)
            self.assertIsNone(point)
        self.assertEqual(choice.reason,"repeated_frames")

    def test_invalid_video_path(self):
        with patch.object(observe.cv,"VideoCapture") as cap:
            for name in (".","0","https://example.invalid/sample.mp4"):
                with self.assertRaises(ValueError):
                    observe.analyze(name,0,10)
            cap.assert_not_called()

    def test_coordinate_projection(self):
        self.assertIsNone(observe.offset(None,960,540))
        for x,y,state in ((480,270,"center"), (495,260,"in_range"), (540,270,"outside")):
            p = observe.offset(Detection(x,y,60,80,.9),960,540)
            self.assertEqual(p,dict(dx=2*x-960,dy=2*y-540,d2=state))


if __name__ == "__main__":
    unittest.main()
