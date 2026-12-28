"""Synthetic low-response screening and Pi/Mac agreement. No I/O to devices."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "gyro_d1"))
import micro
import repeat_three
from measure import Frame, collect
from low_strength import EDGE_IDS, EDGE_ORDER
from low_strength import IDS, ORDER, matched_rows, parse_pi, replay, run_low, sample, save, summarize

T_LINE = "D1境界 " + " ".join(f"{key}=12件/160ms" for key in EDGE_IDS)
LINE = "D1低強度 " + " ".join(f"{key}=12件/160ms" for key in IDS)


def view(dx):
    return [Frame(i/60, i/60, -dx*np.clip((i-24)/9, 0, 1), 0, .91, 0, i/60)
            for i in range(-48, 151)]


class Source:
    commands = ORDER

    def response(self, cmd):
        return cmd // 10 if abs(cmd) > 10 else 0

    def __init__(self):
        self.n = self.cue = self.dropped = 0
        self.index, self.origin, self.step = -1, 0, 0

    def tell(self, line):
        if "▶" in line:
            self.index += 1
            self.origin += self.step
            self.step = self.response(self.commands[self.index])
            self.cue = self.n

    def read(self, timeout):
        self.n += 1
        pos = self.origin + round(self.step * min(1., max(0, self.n-self.cue-20)/9))
        pixels = np.zeros((90,160), np.uint8)
        pixels[0,0] = 127-pos
        return 10+self.n/60, 30+self.n/60, pixels


class BoundarySource(Source):
    commands = EDGE_ORDER

    def response(self, cmd):
        return int(np.sign(cmd))*4 if abs(cmd) >= 16 else 0


class Estimate:
    def __init__(self, gray):
        self.base = int(gray[0,0])

    def measure(self, gray):
        return int(gray[0,0])-self.base, 0., .95


class LowTest(unittest.TestCase):
    def test_zero_and_small_are_data(self):
        for dx in (-.35, 0., .35, -3., 6.):
            row = sample("L02",view(dx),1920)
            self.assertFalse(row["reason"])
            self.assertAlmostEqual(row["move"], dx)
        for problem in ("drops","tail","vertical","reversal","conflict","before"):
            frames = view(3)
            for f in frames:
                if problem == "drops" and f.t > .31:
                    f.dropped = 1
                if problem == "tail" and f.t > 2.1:
                    f.quality = 0
                if problem == "vertical" and f.t > .3:
                    f.y = 10
                if problem == "reversal" and .4 < f.t < .65:
                    f.x = -12
                if problem == "conflict" and .4 < f.t < .5:
                    f.quality, f.reason = 0, "disagreement"
                if problem == "before" and f.t < 0:
                    f.x = f.t * 15
            row = sample("L02", frames, 1920)
            self.assertTrue(row["reason"], problem)
            self.assertIsNone(row["move"])

    def test_noisy_missing_or_contradictory(self):
        rows = [sample(i,view(c*.28),1920) for i,c in zip(IDS,ORDER)]
        lines, bound = summarize(rows,1920)
        self.assertAlmostEqual(bound, .75)
        self.assertTrue(any("最小値は 10" in s for s in lines))
        rows[8]["move"] *= -1
        lines, _ = summarize(rows,1920)
        self.assertTrue(any("ばらつきあり" in s for s in lines))
        self.assertTrue(any("最小値は 20" in s for s in lines))
        rows[0]["move"] = 4.
        self.assertIsNone(summarize(rows,1920)[1])
        rows[0]["reason"] = rows[5]["reason"] = "欠測"
        self.assertIsNone(summarize(rows,1920)[1])

    def test_pi_reject_or_exclude(self):
        for bad in (LINE.replace("L20","L19"),LINE.replace("L01","L00"),LINE+" X",
                    LINE.replace("12件/","13件/"),"D0チェック 01=6件/82ms", LINE[:-5]):
            with self.assertRaises(ValueError):
                parse_pi(bad)
        rows = [sample(i,view(c*.28),1920) for i,c in zip(IDS,ORDER)]
        for token in ("11件/185ms時間上限","12件/170ms中断","0件/?不足","4件/60ms不足","12件/?"):
            copy = matched_rows(rows,LINE.replace("L02=12件/160ms","L02="+token))
            self.assertTrue(copy[1]["reason"])
            self.assertFalse(rows[1]["reason"])
            self.assertTrue(any("強度 80　保留" in s for s in summarize(copy,1920,True)[0]))

    def test_end_to_end(self):
        src = Source()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lines = run_low(collect, src, root, Estimate, src.tell, lambda: 30+src.n/60)
            self.assertEqual(src.index,19)
            self.assertIn("20/20",lines[0])
            self.assertTrue(any("強度 10　判定幅内" in s for s in lines))
            self.assertTrue(any("最小値は 20" in s for s in lines))
            original = (root/"report.html").read_bytes()
            rows, size = replay(root, LINE)
            self.assertEqual(size,(160,90))
            self.assertEqual([r["command"] for r in rows], list(ORDER))
            self.assertTrue(all(not r["reason"] and r["duration_ms"] == 160 for r in rows))
            self.assertEqual(sum(not r["command"] for r in rows),4)
            save(root, rows, *size, matched=True)
            self.assertTrue((root/"matched.html").is_file())
            self.assertEqual((root/"report.html").read_bytes(), original)
            with self.assertRaises(FileExistsError):
                save(root, rows, *size, matched=True)
            path = root/"frames.csv"
            path.write_text(path.read_text().replace("L02,", "L01,",1))
            with self.assertRaises(ValueError):
                replay(root,LINE)

    def test_boundary_screen(self):
        src = BoundarySource()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lines = run_low(collect, src, root, Estimate, src.tell, lambda: 30+src.n/60, edge=True)
            self.assertEqual(src.index, 19)
            self.assertTrue(any("最小値は 16" in s for s in lines))
            self.assertTrue(any("14 は判定幅内、16" in s for s in lines))
            self.assertEqual(sum("右2/2・左2/2" in s for s in lines), 2)
            rows, size = replay(root, T_LINE)
            self.assertEqual([r["command"] for r in rows], list(EDGE_ORDER))
            self.assertEqual(sum(not r["command"] for r in rows), 4)
            save(root, rows, *size, matched=True)
            self.assertIn("T20", (root/"matched.html").read_text())
            with self.assertRaises(ValueError):
                replay(root, LINE)
            with self.assertRaises(ValueError):
                matched_rows(rows, LINE)
            for bad in (T_LINE.replace("T01", "L01"), T_LINE.replace("T20", "T19"),
                        T_LINE.replace("D1境界", "D1低強度"), T_LINE[:-14]):
                with self.assertRaises(ValueError):
                    parse_pi(bad)
            flagged = matched_rows(rows, T_LINE.replace("T04=12件/160ms","T04=9件/182ms時間上限"))
            lines, _ = summarize(flagged, size[0], True)
            self.assertTrue(any("強度 16　保留" in s and "右1/1・左2/2" in s for s in lines))
            self.assertFalse(any("14 は判定幅内、16" in s for s in lines))
            self.assertFalse(any("最小値は" in s for s in lines))
            self.assertTrue(any("下限の判定は保留" in s for s in lines))
            rows[3]["move"] *= -1
            lines, _ = summarize(rows, size[0], True)
            self.assertTrue(any("ばらつきあり" in s and "右1/2・左2/2" in s for s in lines))
            self.assertTrue(any("最小値は 18" in s for s in lines))
            rows[3]["command"] *= -1
            with self.assertRaises(ValueError):
                summarize(rows, size[0], True)

    @unittest.skipUnless(shutil.which("ruby"), "Ruby needed for the Pi protocol test")
    def test_pi_order_and_real_summary(self):
        rb = """
require_relative 'test/gyro_d0_test'
puts GyroD0::Low::ORDER.join(',')
class EchoTest < D0Test
  def run
    @now = @id = 0
    data = {'current_layer_key'=>'up'}
    output = Log.new
    bridge = GyroD0::Bridge.new(GyroD0.options(['--low-strength']), clock: -> { @now }, shared: -> { data }, log: output)
    ([false] + ([true]*26 + [false]*5)*20).each do |down|
      @now += 14_000
      report = raw(down ? [:right] : [])
      bridge.receive(report)
      bridge.transmit(report) { |b| b.bytesize }
      bridge.finish
    end
    summary = GyroD0Summary.new
    output.lines.each { |line| summary.add(line) }
    puts summary.report
    raise 'bad summary' unless summary.clean?
  end
end
EchoTest.new.run
"""
        for kind, option, title, order in (("Low", "--low-strength", "D1低強度 ", ORDER),
                                           ("Threshold", "--threshold", "D1境界 ", EDGE_ORDER),
                                           ("Micro", "--micro", "D1微調整 ", micro.ORDER),
                                           ("RepeatThree", "--repeat-three", "D1反復 ", repeat_three.ORDER)):
            with self.subTest(kind=kind):
                script = rb.replace("::Low::", f"::{kind}::").replace("--low-strength", option)
                result = subprocess.run(["ruby","-e",script],cwd=ROOT,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn(",".join(str(c) for c in order), result.stdout.splitlines())
                line = next(s for s in result.stdout.splitlines() if s.startswith(title))
                checked = parse_pi(line)
                limits = {"Micro": micro.LIMITS, "RepeatThree": repeat_three.LIMITS}.get(kind, [12]*20)
                self.assertEqual([p[1:] for p in checked], [(n, n*14, "") for n in limits])
                expected = {"Micro":40, "RepeatThree":48}.get(kind,192)
                self.assertIn(f"補正書込 {expected} 件",result.stdout)


if __name__ == "__main__":
    unittest.main()
