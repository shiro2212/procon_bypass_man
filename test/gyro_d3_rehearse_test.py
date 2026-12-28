"""Offline transfer from detection through pixel feedback to the D2 model."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import cv2 as cv

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import rehearse as r
from selection import Detection
from bench import summarize


class Rehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)

    def test_one_stage_and_ground_truth(self):
        for x,y in ((-44,20),(30,-19),(16,0),(0,24)):
            with self.subTest(x=x,y=y):
                out = r.run(r.card_seed(x,y),"precision",truth=(x,y))
                self.assertEqual(out["status"],"simulated",out)
                self.assertLess(out["detection_error_px"],2)
                self.assertLessEqual(out["truth_error_px"],5)
                self.assertEqual(len(out["stages"]),1)
                self.assertLess(out["stages"][0]["tracking_max_error_px"],1)

    def test_yaw_then_final_hold(self):
        seed = r.card_seed(100,-30)
        self.assertEqual(r.run(seed)["status"],"stopped")
        out = r.run(seed,"precision",staged=True,truth=(100,-30))
        self.assertEqual(out["status"],"simulated",out)
        first,second = out["stages"]
        self.assertEqual(first["reports"][1],0)
        self.assertEqual(second["target"],tuple(map(round,first["seen_offset"])))
        self.assertLessEqual(out["truth_error_px"],5)

    def test_longer_first_stage_is_bounded(self):
        for x in (-110,-90,90,110):
            self.assertEqual(r.choose(x,-19,staged=True,long_first=True),
                             (60 if x>0 else -60,0))
        self.assertEqual(r.choose(68,-19,staged=True,long_first=True),(34,0))
        with self.assertRaises(r.Stop):
            r.choose(111,-19,staged=True,long_first=True)
        self.assertEqual(r.choose(30,-19,staged=True,long_first=True),(30,-19))

    def test_no_clipping_no_retarget(self):
        self.assertIsNone(r.choose(-3,4,staged=False))
        self.assertEqual(r.choose(2,20,staged=False),(0,20))
        for x,y in ((5.1,12),(25,-7),(111,20),(-103,35),(100,-39),(float("nan"),3)):
            with self.assertRaises(r.Stop):
                r.choose(x,y,staged=True)
        b = Detection(1020,540,50,80,.98)
        shifted = replace(b,x=1000)
        self.assertEqual(r.associate(b,20,0,[shifted,replace(b,x=960)]),shifted)
        for cases in ([],[b],[shifted,shifted],[replace(shifted,score=.6)],
                      [replace(shifted,w=84)],[replace(shifted,x=960)]):
            with self.assertRaises(r.Stop):
                r.associate(b,20,0,cases)

    def test_repeated_frames_no_input_on_loss(self):
        a = r.chart(45,-20)
        with self.assertRaisesRegex(r.Stop,"repeated_frames"):
            r.acquire([(i/60,a) for i in range(6)],60)
        with self.assertRaisesRegex(r.Stop,"time"):
            r.acquire([(0,a),(.100,a)],60)
        seed = r.card_seed(95,-19)
        with patch.object(r,"detect",return_value=[]):
            result = r.run(seed,staged=True)
        self.assertEqual(result["status"],"stopped")
        self.assertEqual(result["stages"],[])
        self.assertIsNone(result["truth_error_px"])

    def test_calibration_only_for_small_same_direction_transfers(self):
        cmd = (12,-120,6,-80)
        prior = dict(reports=[12,0],raw_gz=-128,plateau_x=57.)
        self.assertEqual(r.rescale(cmd,prior),(12,-111,6,-80))
        for change in (dict(raw_gz=128),dict(plateau_x=None),dict(plateau_x=75),
                       dict(reports=[6,0]),dict(plateau_x=0)):
            self.assertEqual(r.rescale(cmd,dict(prior,**change)),cmd)
        self.assertEqual(r.rescale((12,-160,0,0),dict(prior,plateau_x=43)),(12,-160,0,0))
        with self.assertRaises(ValueError):
            r.run(None,adapt=True)

    def test_response_limits(self):
        for kw in (dict(gain=float("nan")), dict(step_change=True), dict(lag_frames=50),
                   dict(pitch_factor=.4),dict(trim_px=-1)):
            with self.assertRaises(ValueError):
                r.Response(**kw)

    def test_stored_seed_and_no_live_source(self):
        with patch.object(r.cv,"VideoCapture") as start:
            for invalid in (".","0","https://example.invalid/sample.mp4"):
                with self.assertRaises(ValueError):
                    r.movie_seed(invalid,0,20)
            start.assert_not_called()
        with TemporaryDirectory() as d:
            source = Path(d)/"fixture.avi"
            # macOS OpenCV 4.6 can return zero PTS for FFV1 after seeking.
            # Use a timestamped MJPEG fixture and keep the real PTS checks.
            writer = cv.VideoWriter(str(source), cv.VideoWriter_fourcc(*"MJPG"),60.,(1920,1080))
            if not writer.isOpened():
                self.skipTest("MJPG unavailable")
            try:
                a = r.chart(44,20)
                for i in range(7):
                    a[:16,:16] = 15*i
                    writer.write(a)
            finally:
                writer.release()
            seed = r.movie_seed(source,1,6)
            self.assertEqual(seed[2],5)
            result = r.run(seed)
            self.assertEqual(result["status"],"simulated",result)
            self.assertIsNone(result["truth_error_px"])
            self.assertIsNone(result["detection_error_px"])
            self.assertTrue(result["synthetic_motion"])

    def test_summary_counts_stops(self):
        row = dict(adapt=False,second_assumptions=dict(step_change=1),
                   status="stopped",reason="outside",stages=[])
        self.assertIn("outside"," ".join(summarize([row])))


if __name__=="__main__":
    unittest.main()
