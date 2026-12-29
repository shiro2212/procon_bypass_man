"""Manual labels are for scoring only, including on targets lost later."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Row, forecasts
from replay_score import labels, cases, comparison, summary


def sample():
    # +2px/frame background motion, +3px/frame motion relative to the wall.
    rows = [Row(k,10+k/60,(400+k*5,310),velocity=(180.,0.)) for k in range(31)]
    truth = {r.frame:r.center for r in rows[::3]}
    wall = {k:(250+2*k,240) for k in truth}
    return rows,truth,wall


class EvaluateTest(unittest.TestCase):
    def test_optional_horizontal_comparison_keeps_original_scores(self):
        rows,truth,_ = sample()
        original = dict(forecasts(rows,.1))
        extra = dict(forecasts(rows,.1,include_paired=True))
        self.assertEqual(len(original[6]),5)
        self.assertEqual(original[6],extra[6][:5])
        self.assertGreater(extra[6][5][0],extra[6][4][0])
        self.assertEqual(extra[6][5][1],extra[6][4][1])
        rows[7] = replace(rows[7],stop="lost",center=None)
        plain = cases(rows,truth,6)
        both = cases(rows,truth,6,include_paired=True)
        self.assertEqual(plain,[(k,t,v[:5]) for k,t,v in both])
        self.assertIsNotNone(both[0][2][5])
        self.assertEqual(both[1][2],(None,)*6)
        self.assertTrue(any("横2組" in line for line in summary(rows,truth)))

    def test_equivalent_lag_and_displacement(self):
        rows,truth,wall = sample()
        for steps in (3,6,9):
            raw = cases(rows,truth,steps)
            locked = cases(rows,truth,steps,wall)
            self.assertEqual(len(raw),len(locked))
            for (_,dt,scores),(_,_,relative) in zip(raw,locked):
                self.assertAlmostEqual(dt,steps/60)
                self.assertAlmostEqual(scores[0][0],5*steps)
                self.assertAlmostEqual(scores[0][1],1000*steps/60)
                self.assertAlmostEqual(scores[1][0],0.)
                self.assertAlmostEqual(scores[2][0],0.)
                self.assertAlmostEqual(relative[0][0],3*steps)
                self.assertAlmostEqual(relative[1][0],0.)

    def test_horizontal_shelf_maintains_height_and_does_not_lead_a_stop(self):
        rows,truth,wall = sample()
        rows[6] = replace(rows[6],velocity=(24.,80.))
        scores = cases(rows,truth,6,wall)[0][2]
        self.assertEqual(scores[0],scores[2])
        self.assertNotEqual(scores[1],scores[2])
        rows[6] = replace(rows[6],velocity=(180.,80.))
        self.assertAlmostEqual(cases(rows,truth,6,wall)[0][2][2][0],0.)

    def test_hold_and_overshoot(self):
        rows,truth,_ = sample()
        truth[12] = truth[6]
        self.assertIsNone(cases(rows,truth,6)[0][2][1][1])
        truth[12] = (445,310)
        self.assertAlmostEqual(cases(rows,truth,6)[0][2][1][1],-100.)

    def test_loss_does_not_erase_a_bad_prediction(self):
        rows,truth,_ = sample()
        rows[7:] = [Row(r.frame,r.pts,None,stop="外観または候補不明") for r in rows[7:]]
        truth[12] = (410,500)
        c = cases(rows,truth,6)
        self.assertEqual(len(c),7)
        self.assertGreater(c[0][2][2][0],100.)
        self.assertFalse(any(c[1][2]))
        self.assertIn("共通1",comparison(c,("A","B","C"))[0])
        self.assertIn("追跡2枚",summary(rows,truth)[2])

    def test_clock_gap_invalidates_the_future_observation(self):
        rows,truth,_ = sample()
        rows[8] = replace(rows[8],pts=rows[7].pts)
        score = cases(rows,truth,6)
        self.assertIsNone(score[0][1])
        self.assertFalse(any(score[0][2]))

    def test_future_mutation_does_not_change_forecast(self):
        rows,_,_ = sample()
        past = dict(forecasts(rows,.1))
        rows[7] = replace(rows[7],center=(700,300))
        self.assertEqual(past[6],dict(forecasts(rows,.1))[6])
        rows[7] = replace(rows[7],center=None)
        self.assertEqual(list(dict(forecasts(rows,.1))),[4,5,6])

    def test_missing_reference_never_means_zero_motion(self):
        rows,truth,wall = sample()
        wall[6] = None
        rows[9] = replace(rows[9],velocity=None)
        c = cases(rows,truth,6,wall)
        self.assertEqual(c[0][0],9)
        self.assertIsNone(c[0][2][1])
        self.assertIn("共通5",comparison(c,("A","B","C"))[0])

    def test_label_format(self):
        with TemporaryDirectory() as root:
            f = Path(root)/"labels.json"
            d = {str(k):[960,540] for k in range(0,13,3)}
            f.write_text(json.dumps(d))
            self.assertEqual(len(labels(f,0,12)),5)
            for bad in (True,[0],[False,22],[1920,0],[0,float("nan")]):
                f.write_text(json.dumps({**d,"3":bad}))
                with self.assertRaises(ValueError):
                    labels(f,0,12)
            for bad in ('{"0":null,"0":null}', '{}', '[]'):
                f.write_text(bad)
                with self.assertRaises(ValueError):
                    labels(f,0,12)


if __name__=="__main__":
    unittest.main()
