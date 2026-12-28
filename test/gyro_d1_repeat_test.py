"""Deterministic D1 two-round integration. No capture hardware or game assets."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from measure import LABELS, ORDER, Reading, run
from repeat import compare
from review import review


class Sim:
    """One sample per 60Hz interval, with six moving intervals in each window."""
    def __init__(self, shifts):
        self.shifts = shifts
        self.dropped = self.n = self.cue = self.origin = self.shift = 0
        self.messages = []

    def tell(self, line):
        self.messages.append(line)
        if "▶" in line:
            self.origin += self.shift
            self.cue = self.n
            self.shift = next(self.shifts)

    def read(self, timeout):
        self.n += 1
        x = 0 if not self.cue else self.shift * min(6, max(0, self.n-self.cue-18)) // 6
        gray = np.zeros((36, 64), np.uint8)
        gray[0, 0] = 127 - self.origin - x
        return 10 + self.n / 60, 30 + self.n / 60, gray


class Estimate:
    def __init__(self, image):
        self.base = int(image[0,0])

    def measure(self, image):
        self.local_dx, self.local_dy, self.local_quality = int(image[0, 0])-self.base, 0, .91
        self.direct_dx, self.direct_dy, self.direct_quality = self.local_dx + .25, 0, .85
        self.check_px = .25
        return self.local_dx, 0., .91


class RepeatTest(unittest.TestCase):
    def test_restart_numbering_round_trip_and_incomplete_pair(self):
        shifts = [12, -12, 18, -18, 24, -24, 12, -12, 18, 0, 24, -24]
        s = Sim(iter(shifts))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lines = run(s, folder, Estimate, s.tell, lambda: 30 + s.n / 60, repeat=True)
            self.assertEqual(sum("▶" in m for m in s.messages), 12)
            self.assertEqual(sum("▶ 押す  1/6" in m for m in s.messages), 2)
            self.assertIn("11/12", lines[0])
            self.assertIn("保留", lines[-3])
            self.assertIn("2.00 / 2.00倍", lines[-2])
            self.assertEqual((folder / "summary.txt").read_text().splitlines(), lines)
            html = (folder / "report.html").read_text()
            self.assertNotIn("http", html)
            with (folder / "measurements.csv").open() as f:
                records = list(csv.DictReader(f))
            self.assertEqual([int(r["trial"]) for r in records], list(ORDER)*2)
            for record, shift in zip(records, shifts):
                if shift == 0:
                    self.assertEqual(record["aim_dx_px"], "")
                    self.assertEqual(record["image_intervals"], "")
                else:
                    self.assertEqual(float(record["aim_dx_px"]), shift)
                    self.assertEqual(record["image_intervals"], "6")
                    self.assertAlmostEqual(float(record["speed_px_s"]), 10*shift)
            for n in (1, 2):
                path = f"round-{n}/report.html"
                self.assertIn(path, html)
                self.assertTrue((folder / path).exists())
                trace = folder / f"round-{n}/frames.csv"
                readings = review(trace)
                self.assertAlmostEqual(readings[0].movement.duration_ms, 100)
                self.assertIn("0.25px", readings[0].diagnostic)
                with trace.open() as f:
                    row = list(csv.DictReader(f))[90]
                self.assertAlmostEqual(float(row["direct_dx"])-float(row["local_dx"]), .25)
                self.assertEqual(row["local_quality"], "0.91")
                self.assertEqual(row["direct_quality"], "0.85")

    def test_never_pool_across_rounds(self):
        seq = [Reading(i, move=x) for i, x in zip(ORDER, (12, -12, 18, -18, 24, -24))]
        with self.assertRaises(ValueError):
            compare([seq], ORDER, LABELS)
        with self.assertRaises(ValueError):
            compare([seq, seq[::-1]], ORDER, LABELS)
        b = [Reading(r.trial, move=r.move*1.1) for r in seq]
        self.assertIn("1.50 / 1.50倍", compare([seq,b], ORDER, LABELS)[1])
        b[1].reason = "追跡方式の不一致"
        self.assertIn("基準比保留", compare([seq,b], ORDER, LABELS)[2])
        b[1].reason, b[1].move = "", -55
        self.assertIn("基準比保留", compare([seq,b], ORDER, LABELS)[1])


if __name__ == "__main__":
    unittest.main()
