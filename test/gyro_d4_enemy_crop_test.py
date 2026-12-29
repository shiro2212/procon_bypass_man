"""Small-enemy recovery without a device, a recording or a trained model."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_crop import CropCheck, _backtrack, _seeds, _appearance
from enemy_replay import process, record
from enemy_track import Detection, Observation


def sample(x=550,score=.09):
    return Detection((x-24,318,x+24,390),score)


def scene(i):
    image = np.full((1080,1920,3),132,np.uint8)
    image[28:109,570:860] = (13,201,240)
    image[28:109,1050:1350] = (217,43,89)
    image[325:350,526:574] = (217,43,89)
    image[350:360,526:574] = (43,35,36)
    image[0,0] = i
    return image


def observation(ok):
    d = sample()
    return Observation(23,d.box,d.score,d.center,ok,
                       (560,354) if ok else None,False,(d.center,))


class CropEvidenceTest(unittest.TestCase):
    def test_flow_checks_the_actual_past_position(self):
        noise = np.random.default_rng(321).integers(30,245,(72,48,3),dtype=np.uint8)
        previous,current = scene(1),scene(2)
        previous[318:390,520:568] = noise
        current[318:390,526:574] = noise
        corr,old,shift,upper,estimate = _backtrack(current,previous,sample(),[sample(544)])
        self.assertFalse(upper)
        self.assertGreater(min(corr,old),.96)
        self.assertAlmostEqual(shift,6,delta=.25)
        np.testing.assert_allclose(estimate,sample(544).box,atol=.25)
        with patch("enemy_crop._flow",return_value=None):
            self.assertIsNone(_backtrack(current,previous,sample(),[sample(544)]))
        self.assertIsNone(_backtrack(current,np.zeros_like(previous),sample(),[]))

    def test_one_frame_is_at_most_one_vote(self):
        seeds = _seeds([sample()],[[sample(515),sample(),sample(596)],[]],[])
        self.assertFalse(seeds)
        self.assertFalse(_seeds([],[[sample()],[sample()]],[]))

    def test_nonviable_current_seed_does_not_suppress_previous_seed(self):
        history = [[sample(445)],[sample(445)],[sample(500)]]
        seeds = _seeds([sample(570)],history,[])
        self.assertEqual([(age,d) for age,d,_ in seeds],[(1,sample(500))])

    def test_small_white_highlights_allowed_broad_cross_rejected(self):
        image = scene(1)
        image[320:325,550:553] = 248
        self.assertIsNotNone(_appearance(image,sample(),(26,128)))
        for start,end in [((536,341),(563,368)),((536,368),(563,341))]:
            cv.line(image,start,end,(255,255,255),4)
        self.assertIsNone(_appearance(image,sample(),(26,128)))


class CropCheckTest(unittest.TestCase):
    def setUp(self):
        self.image = scene(1)
        self.cropper = Mock()
        self.cropper.crop.return_value = [sample(score=.25)]
        motion = (.91,.7,5.,False,sample(545).box)
        for name,value in [("_backtrack",motion),("_appearance",(.25,.06,.07))]:
            p = patch("enemy_crop."+name,return_value=value)
            setattr(self,name,p.start())
            self.addCleanup(p.stop)
        self.seed()

    def seed(self):
        self.check = CropCheck()
        for i in range(3):
            self.assertEqual(self.step(i),([],[]))
        self.cropper.crop.reset_mock()

    def step(self,i,*,now=True,kept=(),blocked=(),t=None,duplicate=False):
        return self.check.update(i,i/60 if t is None else t,self.image,self.image,
                                 [sample()] if now else [],list(kept),list(blocked),self.cropper,
                                 duplicate=duplicate)

    def test_current_and_previous_seed_without_new_forecasts(self):
        for age in (0,1):
            self.seed()
            (row,), (audit,) = self.step(3,now=not age)
            self.assertTrue(row.confirmed)
            self.assertLess(row.id,-1_000_000_000)
            self.assertEqual(record(3,.05,row)[-1],"yolo-crop+d4")
            self.assertIsNone(row.prediction)
            self.assertEqual(audit[5],age)
            self.assertEqual(self.check.summary()["previous_seeds"],age)
            self.assertEqual(self.check.summary()["new_boxes"],1)

    def test_prior_seed_needs_a_strong_crop_at_its_backtracked_position(self):
        self.cropper.crop.return_value = [sample(score=.14)]
        self.assertEqual(self.step(3,now=False),([],[]))
        self.seed()
        self.cropper.crop.return_value = [sample(score=.25)]
        self._backtrack.return_value = (.94,.8,40.,False,sample(590).box)
        self.assertEqual(self.step(3,now=False),([],[]))

    def test_reset_duplicate_index_jump_or_time_gap(self):
        for i,args in ((3,dict(duplicate=True)),(4,{}),(3,dict(t=.15))):
            self.seed()
            self.assertEqual(self.step(i,**args),([],[]))
            self.assertEqual(self.step(i+1),([],[]))
            self.cropper.crop.assert_not_called()

    def test_confirmed_or_blocked_observations_have_priority(self):
        kept = [observation(True)]
        self.assertEqual(self.step(3,kept=kept),(kept,[]))
        self.assertEqual(self.step(4,blocked=[observation(False)]),([],[]))
        self.cropper.crop.assert_not_called()

    def test_pending_id_is_preserved_and_input_is_unchanged(self):
        kept = [observation(False)]
        (row,),_ = self.step(3,kept=kept)
        self.assertTrue(row.confirmed)
        self.assertFalse(kept[0].confirmed)
        self.assertEqual(row.id,kept[0].id)
        self.assertEqual(self.check.summary()["early_boxes"],1)

    def test_rejects_failed_flow_competing_boxes_and_low_correlation(self):
        self.cropper.crop.return_value = [sample(),sample(576,.11)]
        self.assertEqual(self.step(3),([],[]))
        self.cropper.crop.return_value = [sample()]
        for value in (None,(.54,.86,8.,False,sample().box),(.99,.98,0.,False,sample().box)):
            self._backtrack.return_value = value
            self.assertEqual(self.step(4),([],[]))
            self.seed()

    def test_crop_requires_distinct_models_and_compatible_modes(self):
        with TemporaryDirectory() as root:
            out = Path(root)/"bad"
            primary,other = Mock(),Mock()
            for opts in (dict(compare_crop=True),dict(cropper=self.cropper),
                         dict(secondary=other,cropper=other),
                         dict(secondary=other,cropper=self.cropper,compare_scale=True)):
                with self.assertRaises(ValueError):
                    process([],primary,out,**opts)
                self.assertFalse(out.exists())

    def test_standalone_and_compare_outputs_are_identical(self):
        with TemporaryDirectory() as root:
            def run(name,**options):
                frames = ((i,i/60,scene(i)) for i in range(6))
                return process(frames,lambda im:[sample()],root/name,
                               secondary=lambda im:[],**options)
            root = Path(root)
            a = run("old")
            b = run("both",cropper=self.cropper,compare_crop=True)
            c = run("new",cropper=self.cropper)
            self.assertEqual(a,b["v17"])
            self.assertEqual(c,b["v18"])
            self.assertEqual(c["forecasts"],a["forecasts"])
            self.assertGreater(c["crop_checks"]["confirmed_boxes"],0)
            for name,version in (("old","v17"),("new","v18")):
                self.assertEqual((root/name/"tracks.csv").read_bytes(),
                                 (root/"both"/(version+"-tracks.csv")).read_bytes())
            with (root/"both"/"crop-checks.csv").open() as f:
                self.assertEqual([int(r["frame"]) for r in csv.DictReader(f)],[3,4,5])


if __name__=="__main__":
    unittest.main()
