"""Model and legacy numerical replay only. No device access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples" / name) for name in ("gyro_d2", "gyro_d1")]
from point_model import check_x, plan, predict
from targets import CODES, PLAN


class PointModelTest(unittest.TestCase):
    def test_anchors(self):
        for px, nx, strength in ((30, 6, 160), (45, 6, 240), (60, 12, 160)):
            for sign in (-1, 1):
                self.assertEqual(plan(sign * px, 0), (nx, -sign * strength, 0, 0))
        self.assertEqual(predict(6, -160, 3, -160), (30, -19.33))
        self.assertEqual(predict(12, 160, 6, 160), (-60, 33.41))
        self.assertEqual(predict(0, 0, 6, -160), (0, -38.41))
        self.assertEqual(predict(0, 0, 3, 160), (0, 16.50))

    def test_all_supported_points(self):
        # These tolerances cover integer quantization of the model only.
        for x in [0, *range(-60, -5), *range(6, 61)]:
            for y in [0, *range(-38, -7), *range(8, 34)]:
                if not x and not y:
                    continue
                nx, gz, ny, gy = plan(x, y)
                self.assertEqual(nx == 0, x == 0)
                self.assertEqual(ny == 0, y == 0)
                self.assertTrue(not x or gz * x < 0)
                self.assertTrue(not y or gy * y > 0)
                px, py = predict(nx, gz, ny, gy)
                self.assertLess(abs(px - x), .19)
                self.assertLess(abs(py - y), .13)

    def test_reject_noop_invalid_and_out_of_range(self):
        for x, y in ((0, 0), (1, 8), (-5, 8), (61, 0), (-61, 18),
                     (60, 7), (-30, -7), (0, -39), (0, 34), (True, 33),
                     (6, False), (6.0, 0), (30, "18"), (None, 0), (30, float("nan"))):
            with self.assertRaises(ValueError):
                plan(x, y)
        for p in ((0, 0, 0, 0), (0, 1, 3, -160), (3, 0, 0, 0), (6, -241, 0, 0),
                  (6, 160, 6, 59), (12, -161, 0, 0), (0, 0, 3, -161),
                  (0, 0, 12, 160), (3.0, 160, 0, 0)):
            with self.assertRaises(ValueError):
                predict(*p)

    def test_offline_summary(self):
        rows = [dict(trial=code, count=plan(x, 0)[0], end="timeout", sync_half_ms=1,
                     reason="", endpoint_px=abs(x)) for code, x in zip(CODES, PLAN)]
        rows[0].update(endpoint_px=24)
        rows[2].update(reason="追跡不足")
        rows[5].update(end="release")
        with tempfile.TemporaryDirectory() as folder, patch("latency.replay", return_value=(rows, [])):
            timing = Path(folder) / "timing.json"
            data = dict(version=2, shadow_px=list(PLAN), pi=dict(idle_errors=0))
            timing.write_text(json.dumps(data))
            self.assertIn("有効10/12　5px以内9件　平均絶対誤差0.60px", check_x([folder])[-1])
            with self.assertRaises(ValueError):
                check_x([folder, folder])
            for changed in (dict(trim_test=1), dict(pi=dict(idle_errors=1))):
                timing.write_text(json.dumps({**data, **changed}))
                with self.assertRaises(ValueError):
                    check_x([folder])


if __name__ == "__main__":
    unittest.main()
