"""Deterministic checks. No clock, camera, transport or game process."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d2"))
from point_sensitivity import GAINS, RESPONSES, main, simulate, sweep


class SensitivityTest(unittest.TestCase):
    def test_one_trim_cannot_rescue_8px_with_2_6px_response(self):
        # In this hypothesis, 6 reports yield 5 visible updates of 235*.044.
        # The remaining 7.7 px cannot reach the radius even if trim responds.
        a = simulate(-44,"standard",.044,5,2.6)
        self.assertAlmostEqual(a["initial_px"],-51.7)
        self.assertEqual(a["trim"],-60)
        self.assertAlmostEqual(a["after_px"],5.1)
        self.assertFalse(a["hit"])

    def test_error_boundary_and_response(self):
        # Initial 37.5 px for a 30 px target. One 2.5 px correction is enough.
        for response, hit in ((0.,False),(2.49,False),(2.5,True),(2.6,True)):
            a = simulate(30,"standard",.046875,5,response)
            self.assertEqual(a["trim"],60)
            self.assertAlmostEqual(a["after_px"],7.5-response)
            self.assertEqual(a["hit"],hit)
        for gain in (.0525,.05375):
            a = simulate(30,"standard",gain,5,2.5)
            self.assertEqual(a["trim"],60 if gain == .0525 else 0)

    def test_stable_hit_preserved_by_precision(self):
        # Both profiles reach 34 px with these assumptions.
        for profile,steps,expected in (("standard",5,60),("precision",10,0)):
            a = simulate(30,profile,.0425,steps,2.5)
            self.assertAlmostEqual(a["initial_px"],34.)
            self.assertEqual(a["trim"],expected)
            self.assertTrue(a["hit"])

    def test_grid_is_symmetric_and_zero_response_cannot_change_hold(self):
        right,left = list(sweep(45)),list(sweep(-45))
        self.assertEqual(len(right),len(GAINS)*len(RESPONSES)*2*3)
        for a,b in zip(right,left,strict=True):
            self.assertEqual(a["trim"],-b["trim"])
            self.assertAlmostEqual(a["initial_px"],-b["initial_px"])
            self.assertEqual(a["hit"],b["hit"])
            self.assertAlmostEqual(a["after_px"],b["after_px"])
            if not a["response_px"] or not a["trim"]:
                self.assertAlmostEqual(a["before_px"],a["after_px"])
            if not a["response_px"]:
                self.assertEqual(a["hit"],a["before_px"] <= 5)

    def test_reject_invalid_target_steps_or_gain(self):
        for x,gain,steps,r in ((29,.04,5,0),(46,.04,5,0),(30,.04,10,0),
                               (30,float("nan"),5,0),(30,.04,5,-1)):
            with self.assertRaises(ValueError):
                simulate(x,"standard",gain,steps,r)

    def test_machine_readable_output_is_labeled_synthetic(self):
        out = StringIO()
        with redirect_stdout(out):
            main(["--x","-44","--json"])
        report = json.loads(out.getvalue())
        self.assertTrue(report["synthetic"])
        self.assertTrue(report["assumptions"])
        self.assertEqual(report["rows"],list(sweep(-44)))


if __name__ == "__main__":
    unittest.main()
