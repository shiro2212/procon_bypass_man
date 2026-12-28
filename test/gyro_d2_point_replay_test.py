"""Counterfactual decisions must never change the underlying measurements."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples" / name) for name in ("gyro_d2", "gyro_d1")]
from point_replay import simulate, session, summary


def history(px):
    frames = []
    for i in range(-45, 90):
        t = 10 + i / 60
        x = px * max(0, min(1, (i - 5) / 5))
        frames.append(SimpleNamespace(pts=t-.008, received=t, x=-x, y=0., quality=1.,
                                      dropped=0, reason="ok", method="local", check_px=None))
    return frames


class PointReplayTest(unittest.TestCase):
    def test_trim_sign_and_no_artificial_gain(self):
        for px, actual, gz in ((30, 23, -60), (30, 37, 60), (-30, -23, 60),
                               (-30, -37, -60), (-30, -30, 0), (30, -25, 0)):
            trim, measurement = simulate(px, history(actual), 10, 10.08)
            self.assertEqual(trim, gz)
            self.assertEqual(measurement["x"], actual)
            self.assertEqual(measurement["hit"], actual == px)

    def test_no_lookahead(self):
        frames = history(23)
        for frame in frames:
            if frame.received > 10.6:
                frame.x = -37
        trim, measurement = simulate(30, frames, 10, 10.08)
        self.assertEqual(trim, -60)
        self.assertEqual(measurement["x"], 37)

    def test_bad_frames_and_early_end(self):
        for data in (dict(reason="split"), dict(quality=.3), dict(dropped=1), dict(check_px=4.)):
            frames = history(23)
            vars(frames[62]).update(data)
            with self.assertRaises(ValueError):
                simulate(30, frames, 10, 10.08)
        with self.assertRaises(ValueError):
            simulate(30, history(23)[:105], 10, 10.08)

    def test_reject_mismatched_input_before_reading_frames(self):
        with tempfile.TemporaryDirectory() as folder, patch("latency.replay") as replay:
            data = dict(version=2, shadow_px=[], pi=dict(idle_errors=0))
            for mode, change in (("targets", {}), ("gate", {}), ("shadow", dict(gate_test=1)),
                                 ("shadow", dict(trim_test=1)), ("shadow", dict(pi=dict(idle_errors=1)))):
                path = Path(folder)
                (path / "timing.json").write_text(json.dumps({**data, **change}))
                with self.assertRaises(ValueError):
                    session(mode, path)
            replay.assert_not_called()

    def test_exclusion_is_counted(self):
        text = summary([dict(reason="映像欠測"),
                        dict(reason="", trim=60, aligned=False, hit=False),
                        dict(reason="", trim=0, aligned=False, hit=True)])
        self.assertIn("有効 2/3", text)
        self.assertIn("保持条件内 1/2", text)
        self.assertIn("方向一致 0/1", text)


if __name__ == "__main__":
    unittest.main()
