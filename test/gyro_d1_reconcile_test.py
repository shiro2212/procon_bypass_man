"""Pairing, rejection and per-round ratios without hardware or stored logs."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from measure import ORDER, Reading
from kinematics import Motion
from reconcile import load_rounds, model_lines, parse, reconcile, _fit


def sample():
    return "D0チェック 角速度書込成功/受信時刻差（初回加算→初回加算なし、成功行のみ）  " + "  ".join(
        f"{i:02d}={12 if i > 10 else 6}件/{158 if i > 10 else 79}ms" for i in ORDER * 2)


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.readings = []
        for i in ORDER * 2:
            speed = 300 if i in (9,10) else 200
            count = 10 if i > 10 else 5
            self.readings.append(Reading(i, move=speed*count/50, movement=Motion(count, count*20, speed, speed/50, 0)))

    def test_clean_and_one_short(self):
        inputs = parse(sample())
        lines = reconcile(self.readings, inputs)
        self.assertIn("1.500倍", lines[14])
        self.assertIn("1.50倍", lines[13])
        tokens = sample().split()
        tokens[11] = "10=5件/94ms時間上限"
        lines = reconcile(self.readings, parse(" ".join(tokens)))
        self.assertIn("除外（時間上限）", lines[9])
        self.assertIn("1.50倍", lines[12])
        self.assertIn("強度1.5倍  保留", lines[13])
        self.assertIn("2.00倍", lines[13])
        self.assertIn("3回", lines[14])
        self.assertTrue(all(r.valid for r in self.readings))

    def test_reject_wrong_order_count_missing_and_flagged(self):
        line = sample()
        for bad in (line.replace("01=", "02=", 1), line.rsplit(" ",1)[0], line+" "+line,
                    line.replace("件/", "件x"), line+"\nother", ""):
            with self.assertRaises(ValueError):
                parse(bad)
        for bad in ("5件/80ms", "6件/?", "6件/80ms中断", "2件/13ms不足"):
            lines = reconcile(self.readings, parse(line.replace("6件/79ms", bad, 1)))
            self.assertIn("基準比保留", lines[12])
            self.assertIn("1.50倍", lines[13])
        with self.assertRaises(ValueError):
            reconcile(self.readings[::-1], parse(line))
        self.readings[0].reason = "映像の欠落"
        self.assertIn("基準比保留", reconcile(self.readings, parse(line))[12])

    def test_fit_is_out_of_sample_and_excludes_flagged_rows(self):
        gain, error = _fit([1, 2, 3], [2, 4, 6])
        self.assertEqual((gain, error), (2., 0.))
        _, error = _fit([1, 2, 3], [2, 4, 9])
        self.assertAlmostEqual(error, (9/13 + 1.8 + 3)/3)
        p = parse(sample().replace("6件/79ms", "5件/92ms時間上限", 1))
        lines = model_lines(self.readings, p)
        self.assertIn("11回", lines[0])
        self.readings[0].move = 1200
        self.assertEqual(model_lines(self.readings, p), lines)
        self.assertIn("保留", model_lines(self.readings[:5], p[:5])[0])

    def test_distinct_compatible_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for n in (1,2):
                block = root / f"round-{n}"
                block.mkdir()
                path = block / "frames.csv"
                path.write_text("trial,width,height,pts_s,received_mono_s,relative_pts_s,background_dx_px,"
                                "background_dy_px,quality,drops\n" + "".join(
                                f"{i},1280,720,{n*100+i},0,0,0,0,1,0\n" for i in ORDER))
            self.assertEqual(len(load_rounds(root)), 12)
            path.write_text((root/"round-1"/"frames.csv").read_text())
            with self.assertRaises(ValueError):
                load_rounds(root)


if __name__ == "__main__":
    unittest.main()
