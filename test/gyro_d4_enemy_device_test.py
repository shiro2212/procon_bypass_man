"""Synthetic evidence and one-pass version comparisons. No video or device."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_device import DeviceFilter, consistent, signature
from enemy_replay import process
from enemy_track import Detection, Observation


def scene(index=0,*,cap=True,x=500):
    im = np.full((1080,1920,3),104,np.uint8)
    im[0,0] = index
    if cap:
        cv.ellipse(im,(x,344),(11,6),0,0,360,(16,16,16),-1)
        cv.rectangle(im,(x-2,348),(x+2,367),(16,16,16),-1)
        cv.ellipse(im,(x-1,348),(4,2),0,0,360,(143,143,143),-1)
    return im


def detection(x=500):
    return Detection((x-22,330,x+22,390),.65)


def row(k=1,x=500,gap=0):
    d = detection(x)
    return Observation(k,d.box,None if gap else .65,d.center,True,(x+3,361),False,
                       (d.center,),gap=gap)


class DeviceTest(unittest.TestCase):
    def test_shape_is_box_relative_and_requires_contrast(self):
        for x in (310,500,1410):
            hit = signature(scene(x=x),detection(x).box)
            self.assertIsNotNone(hit)
            self.assertTrue(consistent(hit,hit))
        plain = scene(cap=False)
        self.assertIsNone(signature(plain,detection().box))
        self.assertIsNone(signature(plain,(2,330,46,390)))
        self.assertIsNone(signature(plain,(400,300,580,580)))
        cv.line(plain,(500,320),(500,401),(14,14,14),5)
        self.assertIsNone(signature(plain,detection().box))

    def test_score_and_location_must_agree(self):
        evidence = (.73,(40,28),1.)
        self.assertFalse(consistent(None,evidence))
        self.assertFalse(consistent(evidence,(.7,(60,27),1.)))
        self.assertFalse(consistent(evidence,(.7,(41,27),.6)))
        self.assertFalse(consistent((.61,(41,26),1.),(.61,(41,26),1.)))

    def test_same_id_only_and_reject_later_gaps(self):
        screen = DeviceFilter()
        a,b = row(),row(2,700)
        im = scene()
        self.assertEqual(screen.update(im,[a,b]),([a,b],[]))
        self.assertEqual(screen.update(im,[a,b]),([b],[a]))
        gap = row(gap=1)
        self.assertEqual(screen.update(im,[gap]),([],[gap]))
        self.assertEqual(screen.update(im,[]),([],[]))
        self.assertEqual(screen.update(im,[a]),([a],[]))

    def test_no_votes_from_optical_only_rows_or_expired_evidence(self):
        screen = DeviceFilter()
        for r in (row(),row(gap=1),row(gap=2),row()):
            self.assertEqual(screen.update(scene(),[r]),([r],[]))
        screen.update(scene(),[row(gap=1)])
        self.assertEqual(screen.update(scene(),[row()]),([],[row()]))

    @patch("enemy_replay.displacement",return_value=None)
    def test_compare_matches_separate_runs_and_calls_yolo_once(self,flow):
        def frames():
            for i in range(13):
                yield i,i/60,scene(i)
        detector = Mock(return_value=[detection(),detection(700)])
        with TemporaryDirectory() as path:
            root = Path(path)
            trial = root/"all"
            summary = process(frames(),detector,trial,compare=True)
            self.assertEqual(detector.call_count,13)
            for key,opts in (("v13",dict(bridge=False)),("v14",dict(devices=False)),("v15",{})):
                folder = root/key
                self.assertEqual(process(frames(),detector,folder,**opts),summary[key])
                self.assertEqual((folder/"tracks.csv").read_bytes(),
                                 (trial/f"{key}-tracks.csv").read_bytes())
            self.assertEqual(summary["v14"]["forecasts"],18)
            self.assertEqual(summary["v15"]["forecasts"],9)
            self.assertEqual(summary["v15"]["device_vetoes"],
                             dict(ids=1,confirmed_boxes=11,forecasts=9))
            with (trial/"device-vetoes.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertTrue(all(r["id"]=="1" for r in rows))

    def test_incompatible_modes_fail_before_creating_output(self):
        with TemporaryDirectory() as folder:
            for opts in (dict(bridge=False),dict(devices=False)):
                out = Path(folder)/"new"
                with self.assertRaises(ValueError):
                    process([],None,out,compare=True,**opts)
                self.assertFalse(out.exists())


if __name__=="__main__":
    unittest.main()
