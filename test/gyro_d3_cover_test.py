"""Post-release and replay checks with artificial calibration patterns."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from balloon_click import describe_view, measure_view
from click_lock import _fit, find
from cover import HeldView, Reference, stable
import cover_check as check
from gyro_d3_marker_test import draw
from rehearse import chart


class CoverTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cls.ref = chart(36,0)
        cls.b = _fit(cls.ref,find(cls.ref)[0])
        cls.times = [10.711+i/60 for i in range(15)]

    def test_partial_cover_uses_centered_crop_without_writing(self):
        model = Reference(self.ref,self.b)
        img = chart(-4,3)
        cv.circle(img,(960,540),14,(240,50,200),-1)
        before = img.copy()
        x,y = model.locate(img)
        self.assertEqual(model.locate(img[340:740,760:1160]),(x,y))
        self.assertAlmostEqual(x,956,delta=1.)
        self.assertAlmostEqual(y,543,delta=2.5)
        np.testing.assert_array_equal(img,before)

    def test_missing_or_boundary_peak_not_usable(self):
        model = Reference(self.ref,self.b)
        self.assertIsNone(model.locate(np.zeros_like(self.ref)))
        self.assertIsNone(model.locate(chart(18,0)))
        self.assertIsNone(model.locate(chart(45,0)))
        self.assertIsNone(model.locate(self.ref,1,1))
        blank = Reference(np.zeros_like(self.ref),self.b)
        self.assertIsNone(blank.locate(self.ref))
        with self.assertRaises(ValueError):
            model.locate(self.ref[:,20:])

    def test_unstable_and_low_coverage(self):
        self.assertIsNone(stable([(0.,1.)]*9,10))
        self.assertIsNone(stable([(0.,1.)]*11,15))
        self.assertIsNone(stable([(0.,1.)]*14+[(0.,4.)],15))
        self.assertIsNone(stable([(0.,1.)]*14+[(float("nan"),4.)],15))
        self.assertEqual(stable([(3.,4.)]*12,15)["error"],5.)

    def test_result_separates_target_marker_and_unknown(self):
        for visible in (False,True):
            view = HeldView(self.ref,self.b)
            image = chart(-2,2)
            if visible:
                draw(image,972,484)
            for t in self.times:
                view.keep(t,image)
            image[:] = 0
            row = view.after_release(self.times)
            self.assertLess(row["screen"]["error"],5)
            if visible:
                self.assertGreater(row["relative"]["error"],55)
                self.assertEqual(row["marker"]["dx"],12.)
                self.assertAlmostEqual(row["relative"]["dx"],-14,delta=1)
            else:
                self.assertIsNone(row["relative"])
                self.assertIn("未計測",describe_view(row))
            self.assertFalse(view.frames)
            self.assertIsNone(view.reference)
            json.dumps(row,allow_nan=False)

    def test_late_or_missing_frames_do_not_get_interpolated(self):
        view = HeldView(self.ref,self.b)
        image = chart(0,0)
        for i in range(70):
            view.keep(9+i/60,image)
        self.assertEqual(len(view.frames),48)
        self.assertIsNone(view.after_release(self.times))
        self.assertFalse(view.frames)
        view = HeldView(self.ref,self.b)
        for t in self.times:
            view.keep(t,image)
        self.assertIsNone(view.after_release(self.times[:6]+self.times[7:]))
        self.assertFalse(view.frames)

    def test_diagnostics_cannot_change_verdict_or_run_after_abort(self):
        view = HeldView(self.ref,self.b)
        record = {"complete":False}
        with patch.object(view,"after_release") as process:
            self.assertIsNone(measure_view(view,record,{"estimated_error":2.}))
            process.assert_not_called()
        self.assertIsNone(view.reference)
        record = {"complete":True,"rows":[[(0.,t),{"first":10.}] for t in self.times]}
        view = HeldView(self.ref,self.b)
        score = {"state":"CHECK","estimated_error":2.,"background":{"dx":0.,"dy":2.}}
        before = json.dumps(score)
        for t in self.times:
            view.keep(t,chart(0,0))
        self.assertIsNotNone(measure_view(view,record,score)["screen"])
        self.assertEqual(json.dumps(score),before)

    def test_cross_check_withholds_conflicting_or_unverified_diagnostic(self):
        rows = [[(0.,t),{"first":10.}] for t in self.times]
        record = {"complete":True,"rows":rows}
        near = {"dx":0.,"dy":2.}
        far = {"dx":-4.,"dy":2.}
        for checks in ({},{"background":far},{"background":near,"rim":far},
                       {"background":near,**far}):
            view = HeldView(self.ref,self.b)
            score = {"state":"CHECK","estimated_error":2.,**checks}
            image = chart(0,0)
            draw(image,972,484)
            for t in self.times:
                view.keep(t,image)
            data = measure_view(view,record,score)
            self.assertTrue(data["disagreement"])
            self.assertIsNone(data["screen"])
            self.assertIsNone(data["relative"])
            self.assertIn("保留",describe_view(data))
            self.assertEqual(score["state"],"CHECK")

    def test_loss_or_gap_cannot_reacquire_and_keeps_denominator(self):
        for t,image in ((.017,np.zeros_like(self.ref)),(.1,self.ref)):
            stream = iter([(0.,self.ref),(t,image),(t+.017,self.ref)])
            rows = list(check.observe(stream,1,2,3,996,540))
            self.assertEqual([r.position for r in rows],[None,None])
            lines = check.report(rows,{2:[996,540],3:[996,540]})
            self.assertIn("追跡0/2",lines[1])
            with self.assertRaises(ValueError):
                check.report(rows,{2:[996,540]})
        with self.assertRaises(ValueError):
            list(check.observe(iter([(0.,self.ref)]),1,2,3,710,470))

    def test_invalid_labels_and_null(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"truth.json"
            for s in ('{}[]','[]','{"3":[0,true]}','{"3":[1,1080]}','{"2":null,"2":[0,1]}'):
                path.write_text(s)
                with self.assertRaises(ValueError):
                    check.read_truth(path)
            path.write_text('{"2":null,"3":[10,20]}')
            truth = check.read_truth(path)
            rows = [check.Observation(i,(11,20),None,(),i/60) for i in (2,3)]
            self.assertIn("追跡1/1",check.report(rows,truth)[1])

    def test_check_actual_times_even_when_frame_number_looks_right(self):
        with TemporaryDirectory() as d,patch.object(cv,"VideoCapture") as open_cap:
            path = Path(d)/"test.mov"
            path.touch()
            cap = open_cap.return_value
            cap.read.return_value = True,self.ref
            cap.get.side_effect = [0.,0.,17.,34.]
            with self.assertRaisesRegex(ValueError,"時刻"):
                list(check.measure(path,[(0,1,2,996,540,34,51)]))
            cap.release.assert_called_once()


if __name__=="__main__":
    unittest.main()
