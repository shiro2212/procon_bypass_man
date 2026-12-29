"""Synthetic end-to-end weak detections and vetoes. No capture or controller."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_replay import process, record
from enemy_track import Detection, Observation
from enemy_weak import WeakStarts


def box(i,score=.08):
    x = 504+4*i
    return Detection((x-22,324,x+22,396),score)


def scene(i,*,reverse=False,ally=False,seed=26,white=False):
    own,other = (18,210,235),(215,41,91)
    if reverse:
        own,other = other,own
    image = np.full((1080,1920,3),95,np.uint8)
    image[28:109,570:860] = own
    image[28:109,1050:1350] = other
    rng = np.random.default_rng(seed)
    palette = np.uint8([other if not ally else own,(30,39,36),(178,165,161)])
    tile = palette[rng.choice(3,size=(36,22),p=[.54,.25,.21])]
    x,y,u,v = box(i).box
    image[y:v,x:u] = np.repeat(np.repeat(tile,2,axis=1),2,axis=0)
    if white:
        image[y+18:v-18,x+10:u-10] = 255
    return image


def pending(i):
    d = box(i)
    return Observation(17,d.box,d.score,d.center,False,None,False,(d.center,))


class WeakTest(unittest.TestCase):
    def setUp(self):
        self.tracker = WeakStarts()
        self.prev = None

    def step(self,i,*,t=None,keep=(),reject=(),detections=None,duplicate=False,**kwargs):
        image = scene(i,**kwargs)
        rows,extras = self.tracker.update(i,i/60 if t is None else t,self.prev,image,
            [box(i)] if detections is None else detections,list(keep),list(reject),
            duplicate=duplicate)
        self.prev = image
        return rows

    def test_real_bridge_confirms_only_after_two_matches(self):
        self.assertFalse(self.step(0))
        self.assertFalse(self.step(1))
        row, = self.step(2)
        self.assertTrue(row.confirmed and row.weak)
        self.assertEqual(record(2,2/60,row)[-1],"yolo+d4")
        self.assertLess(row.id,0)
        self.assertEqual(self.step(3)[0].id,row.id)
        self.assertFalse(self.step(4,detections=[]))
        self.assertFalse(self.step(5))
        self.assertFalse(self.step(6))
        self.assertNotEqual(row.id,self.step(7)[0].id)

    def test_same_rule_with_reversed_team_colors(self):
        for i in range(3):
            rows = self.step(i,reverse=True)
        self.assertEqual(len(rows),1)
        self.assertIsNone(rows[0].prediction)

    def test_early_confirmation_never_changes_the_base_row(self):
        self.step(0)
        self.step(1)
        original = pending(2)
        row, = self.step(2,keep=[original])
        self.assertEqual((row.id,row.box,row.confirmed,row.weak),(17,original.box,True,True))
        self.assertFalse(original.confirmed or original.weak)
        self.assertIsNone(row.prediction)

    def test_ambiguous_missing_and_rejected_rows_have_no_second_chance(self):
        for opts in (dict(reject=[pending(2)]),dict(ally=True),dict(white=True),
                     dict(detections=[]),dict(seed=71),dict(duplicate=True),
                     dict(t=.06),dict(detections=[box(2),Detection((510,324,554,396),.1)])):
            with self.subTest(options=opts):
                self.step(0)
                self.step(1)
                self.assertFalse(self.step(2,**opts))
                self.assertFalse(self.step(3))
        self.step(0)
        self.step(1)
        self.assertFalse(self.step(3))

    def test_strong_only_and_very_weak_do_not_start(self):
        for score in (.30,.055,.035):
            for i in range(5):
                self.assertFalse(self.step(i,detections=[box(i,score)]))

    def test_confirmed_track_has_priority(self):
        from dataclasses import replace
        self.step(0)
        self.step(1)
        row = replace(pending(2),confirmed=True,prediction=(570.,350.))
        self.assertEqual(self.step(2,keep=[row]),[row])

    def test_appearance_alone_cannot_overrule_exclusions(self):
        for method,value in (("teammate",True),("signature",(.8,(1,1),1)),("_teams",None)):
            with patch("enemy_weak."+method,return_value=value):
                for i in range(4):
                    self.assertFalse(self.step(i))

    def test_comparison_adds_detections_without_forecasts(self):
        with TemporaryDirectory() as root:
            def frames():
                return ((i,i/60,scene(i)) for i in range(7))
            def detector():
                samples = iter(box(i) for i in range(7))
                return lambda image:[next(samples)]
            out = Path(root)/"both"
            summary = process(frames(),detector(),out,compare_weak=True)
            self.assertEqual(summary["v15"]["confirmed_boxes"],0)
            self.assertEqual(summary["v16"]["weak_starts"]["new_boxes"],5)
            self.assertEqual(summary["v16"]["forecasts"],0)
            with (out/"weak-starts.csv").open() as f:
                self.assertEqual([int(row["frame"]) for row in csv.DictReader(f)],list(range(2,7)))
            single = Path(root)/"single"
            self.assertEqual(summary["v16"],process(frames(),detector(),single,weak=True))
            self.assertEqual((single/"tracks.csv").read_bytes(),(out/"v16-tracks.csv").read_bytes())


if __name__=="__main__":
    unittest.main()
