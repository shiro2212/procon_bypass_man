"""Stationary target rounding and hold score, with no device access."""
from copy import deepcopy
from math import hypot, inf, nan
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
from click_plan import center_score, click_target
from point_model import PROFILES, plan, predict
from gyro_d2_diagnostics_test import fixture


class ClickPlanTest(unittest.TestCase):
    def test_integer_grid_preserves_every_previously_legal_d2_target(self):
        for profile in PROFILES:
            original = additional = centered = rejected = 0
            for x in range(-60, 61):
                for y in range(-38, 34):
                    try:
                        plan(x, y, profile)
                    except ValueError:
                        pass
                    else:
                        self.assertEqual(click_target(x, y, profile), (x, y))
                        original += 1
                        continue
                    try:
                        target = click_target(x, y, profile)
                    except ValueError:
                        self.assertGreater(hypot(x, y), 5)
                        rejected += 1
                        continue
                    if target is None:
                        self.assertLessEqual(hypot(x, y), 5)
                        centered += 1
                    else:
                        self.assertIn(0, target)
                        px, py = predict(*plan(*target, profile))
                        self.assertLessEqual(hypot(px-x, py-y), 5)
                        additional += 1
            self.assertEqual((original, additional, centered, rejected), (6437, 1336, 81, 858))

    def test_noop_uses_actual_radius_and_keeps_small_axis_still(self):
        for offset in ((0, 0), (3, -4), (-5., 0.), (4.4, 2.1)):
            self.assertIsNone(click_target(*offset))
        for offset, expected in (((-40., 3.8), (-40, 0)), ((4., -8.2), (0, -8)),
                                 ((60, -38), (60, -38)), ((-60, 33), (-60, 33))):
            self.assertEqual(click_target(*offset), expected)

    def test_never_choose_unsupported_component_or_clamp(self):
        for offset in ((3.2, 4), (30, -4.2), (5, 8), (5.49, 0), (60, 7.49),
                       (0, -7.1), (61, 0), (-60.01, -12), (25, 33.01), (0, -38.01),
                       (nan, 15), (10, -inf), (20, True), (False, 0),
                       (None, 18), ("9", -17), (10**400, 0)):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                click_target(*offset)
        with self.assertRaises(ValueError):
            click_target(0, 0, "missing")

    def test_model_aware_rounding(self):
        self.assertEqual(click_target(-44.5, 0), (-45, 0))
        self.assertEqual(click_target(12.49, 0), (13, 0))
        for profile in PROFILES:
            changed = 0
            # Tenths of a pixel. Only compare already eligible D2 offsets.
            for axis, lower, upper, minimum in ((0, -600, 600, 6), (1, -380, 330, 8)):
                for t in range(lower, upper+1):
                    if abs(t) < minimum*10:
                        continue
                    x, y = (t/10, 0) if not axis else (0, t/10)
                    rounded = round(x), round(y)
                    target = click_target(x, y, profile)
                    old, new = (plan(*item, profile=profile) for item in (rounded, target))
                    self.assertEqual(new[::2], old[::2])
                    self.assertTrue(all(type(v) is int for v in target))
                    a, b = predict(*old), predict(*new)
                    self.assertLessEqual(hypot(b[0]-x, b[1]-y), hypot(a[0]-x, a[1]-y))
                    changed += old != new
            self.assertGreater(changed, 0)

    def test_fixed_center_rescore_never_changes_decision_history(self):
        for profile in PROFILES:
            rec = fixture(end=25, profile=profile)
            original = deepcopy(rec)
            self.assertTrue(rec["score"]["hit"])
            self.assertEqual(center_score(rec, 30, -19), rec["score"])
            score = center_score(rec, 30.1, -19)
            self.assertAlmostEqual(score["error"], 5.1)
            self.assertFalse(score["hit"])
            self.assertEqual(score["inside"], 0)
            self.assertIsNone(score["arrival_ms"])
            self.assertEqual(rec, original)

    def test_no_center_score_on_unverified_hold_or_mismatched_target(self):
        bad = fixture()
        bad["rows"][-2][1]["age"] = -2.
        for rec in (bad, fixture(n=58), fixture(startup=1), fixture(write=False), {}):
            with self.assertRaises(ValueError):
                center_score(rec, 30, -19)
        for center in ((31, -19), (0, 0), (30, nan), (-30, 19)):
            with self.assertRaises(ValueError):
                center_score(fixture(), *center)


if __name__ == "__main__":
    unittest.main()
