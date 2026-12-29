"""Causal second-resolution checks on synthetic images only."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_replay import process, record
from enemy_scale import ScaleCheck
from enemy_track import Detection, Observation


def sample(x=550,score=.09):
    return Detection((x-24,318,x+24,390),score)


def frame(i=0):
    image = np.full((1080,1920,3),142,np.uint8)
    image[28:109,570:860] = (13,201,240)
    image[28:109,1050:1350] = (217,43,89)
    image[325:350,526:574] = (217,43,89)
    image[350:360,526:574] = (43,35,36)
    image[0,0] = i
    return image


def primary(confirmed):
    d = sample()
    return Observation(5,d.box,d.score,d.center,confirmed,
                       (553,354) if confirmed else None,False,(d.center,))


class ScaleTest(unittest.TestCase):
    def setUp(self):
        self.second = Mock(return_value=[sample(score=.23)])
        self.tracker = ScaleCheck()
        self.image = frame()

    def step(self,i,boxes=None,*,t=None,kept=(),blocked=(),duplicate=False):
        return self.tracker.update(i,i/60 if t is None else t,self.image,
            [sample()] if boxes is None else boxes,list(kept),list(blocked),self.second,
            duplicate=duplicate)

    def seed(self):
        for i in range(3):
            self.assertEqual(self.step(i),([],[]))

    def test_first_three_frames_cannot_confirm(self):
        self.seed()
        self.second.assert_not_called()
        (row,),audit = self.step(3)
        self.assertTrue(row.confirmed and row.scale_checked)
        self.assertIsNone(row.prediction)
        self.assertEqual((row.gap,row.score,row.center),(0,.23,(550,354)))
        self.assertEqual(record(3,3/60,row)[-1],"yolo-pair")
        self.assertEqual(audit[0][-2:],(3,"secondary"))
        self.assertEqual(self.tracker.summary(),
            dict(secondary_frames=1,confirmed_boxes=1,early_boxes=0,new_boxes=1))

    def test_two_agreeing_scores_can_keep_primary_geometry(self):
        self.seed()
        self.second.return_value = [sample(552,.08)]
        (row,),audit = self.step(3,[sample(score=.13)])
        self.assertEqual((row.center,row.score,audit[0][-1]),((550,354),.13,"primary"))

    def test_early_confirmation_is_a_copy_and_uses_original_id(self):
        self.seed()
        original = primary(False)
        (row,),audit = self.step(3,kept=[original])
        self.assertEqual(row.id,original.id)
        self.assertFalse(original.confirmed or original.scale_checked)
        self.assertTrue(row.confirmed)
        self.assertEqual(self.tracker.summary()["early_boxes"],1)

    def test_confirmed_and_rejected_have_priority(self):
        self.seed()
        r = primary(True)
        self.assertEqual(self.step(3,kept=[r]),([r],[]))
        self.assertEqual(self.step(4,blocked=[r]),([],[]))
        self.second.assert_not_called()

    def test_duplicate_skipped_index_or_spaced_timestamps_clear_support(self):
        for i,kwargs in [(3,dict(duplicate=True)),(5,{}),(3,dict(t=.09))]:
            self.seed()
            self.assertEqual(self.step(i,**kwargs),([],[]))
            self.assertEqual(self.step(i+1),([],[]))

    def test_disagreement_and_absent_or_weak_views(self):
        self.seed()
        for second in [[],[sample(585,.22)],[sample(score=.04)],
                       [sample(550,.3),sample(576,.28)]]:
            self.second.return_value = second
            self.assertEqual(self.step(3),([],[]))
            self.seed()
        self.second.return_value = [sample(score=.5)]
        for i,score in enumerate([.04,.16,.65],3):
            self.assertEqual(self.step(i,[sample(score=score)]),([],[]))

    def test_one_frame_cannot_supply_three_votes(self):
        self.step(0,[sample(515),sample(549),sample(585)])
        self.step(1,[])
        self.step(2,[])
        self.assertEqual(self.step(3),([],[]))

    def test_vetoes_and_flat_color(self):
        self.seed()
        with patch("enemy_scale.teammate",return_value=True):
            self.assertEqual(self.step(3),([],[]))
        with patch("enemy_scale.signature",return_value=(.82,(42,32),1)):
            self.assertEqual(self.step(4),([],[]))
        self.image[300:400] = (217,43,89)
        self.assertEqual(self.step(5),([],[]))
        self.second.assert_not_called()

    def test_detector_cannot_corroborate_itself(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"out"
            with self.assertRaises(ValueError):
                process([],self.second,path,secondary=self.second)
            self.assertFalse(path.exists())

    def test_direct_and_compare_outputs_agree_on_additions(self):
        with TemporaryDirectory() as root:
            def frames():
                return ((i,i/60,frame(i)) for i in range(7))
            def detect(im):
                return [sample()]
            folder = Path(root)
            both = process(frames(),detect,folder/"both",secondary=self.second,compare_scale=True)
            one = process(frames(),detect,folder/"one",secondary=self.second)
            self.assertEqual(one,both["v17"])
            self.assertEqual((both["v16"]["confirmed_boxes"],one["confirmed_boxes"]),(0,4))
            self.assertEqual(one["forecasts"],0)
            with (folder/"both"/"scale-checks.csv").open() as f:
                self.assertEqual([int(row["frame"]) for row in csv.DictReader(f)],[3,4,5,6])
            self.assertEqual((folder/"both"/"v17-tracks.csv").read_bytes(),
                             (folder/"one"/"tracks.csv").read_bytes())


if __name__=="__main__":
    unittest.main()
