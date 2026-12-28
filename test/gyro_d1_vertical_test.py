"""Offline vertical cue, tracking, replay and Pi protocol tests."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "gyro_d1"))
from measure import Frame, collect
import vertical as v

TRACKING = "--tracking" in sys.argv
if TRACKING:
    sys.argv.remove("--tracking")

LINE = "D1縦 " + " ".join(
    f"{key}={n}件/{n*14}ms/{1400 if c else 0}ms"
    for key, n, c in zip(v.IDS, v.LIMITS, v.ORDER))


def view(dy, tail=0):
    return [Frame(t, t, 0, dy*np.clip((t-.35)/.1, 0, 1) +
                  (tail-dy)*np.clip((t-1.85)/.65, 0, 1), .99, 0, t)
            for t in (i/60 for i in range(-48, 241))]


class Source:
    def __init__(self):
        self.n = self.dropped = self.amplitude = 0
        self.cue = -500
        self.holds = []
        self.messages = []
        self.order = iter(zip(v.ORDER, v.LIMITS))

    def tell(self, msg):
        self.messages.append(msg)
        if "▶" in msg:
            c, limit = next(self.order)
            self.cue = self.n
            self.amplitude = int(np.sign(c))*limit*4
        if "■" in msg:
            self.holds.append((self.n-self.cue)/60)

    def read(self, timeout):
        self.n += 1
        t = (self.n-self.cue)/60
        y = round(self.amplitude * min(1., max(0., min((t-.35)/.10, (2.50-t)/.65))))
        return self.n/60, self.clock(), self.render(y)

    def clock(self):
        return 20+self.n/60

    def render(self, y):
        frame = np.zeros((90,160), dtype=np.uint8)
        frame[0,0] = y+127
        return frame


class SyntheticTracker:
    def __init__(self, image):
        self.baseline = int(image[0,0])

    def measure(self, image):
        return 0, int(image[0,0])-self.baseline, 1


class VerticalTest(unittest.TestCase):
    def test_hold_vs_tail_and_noise(self):
        for key, dy in (("V02",12), ("V03",-12)):
            row = v.sample(key, view(dy, dy/4), 1920)
            self.assertEqual((row["reason"], row["height"], row["late"]), ("", dy, dy/4))
        for lo, hi in ((.25, .89), (1.40, 2.4)):
            frames = view(0)
            for f in frames:
                if lo < f.t < hi:
                    f.y = 14
            self.assertIn("区間外", v.sample("V02", frames, 1920)["reason"])
        self.assertTrue(v.sample("V02", [], 1920)["reason"])
        for fault in ("dropped","quality","reason","t","x","y","restless"):
            frames = view(12)
            for f in frames:
                if fault=="restless" and f.t<0:
                    f.y = 6*np.sin(f.t*20)
                if .95<f.t<1.12:
                    if fault=="quality": f.quality = 0
                    if fault=="reason": f.reason = "disagreement"
                    if fault=="t": f.t = 0
                    if fault=="x": f.x = float("nan")
                    if fault=="y": f.y = 19
                if fault=="dropped" and f.t>1: f.dropped += 1
            self.assertTrue(v.sample("V02",frames,1920)["reason"], fault)
        frames = view(12)
        for f in frames:
            if f.t>.5: f.x = 6
        self.assertIn("横", v.sample("V02",frames,1920)["reason"])

    def test_strict_pairing(self):
        for bad in (LINE.replace("V07", "V06"), LINE.replace("V01=3", "V01=4"),
                    LINE.replace("D1縦", "D1反復"), LINE.split(" V12")[0], LINE+" extra"):
            with self.assertRaises(ValueError):
                v.parse_pi(bad)
        rows = [v.sample(k, view(c/10), 1920) for k, c in v.COMMAND.items()]
        for text in ("2件/42ms/1400ms時間上限","3件/42ms/899ms","3件/42ms/1957ms中断",
                     "3件/141ms/1400ms","0件/?/?不足", "3件/42ms/1990ms"):
            one = v.matched(rows, LINE.replace("V02=3件/42ms/1400ms", "V02="+text))
            self.assertTrue(one[1]["reason"],text)
            self.assertIn("上3件　有効 1/2　判定保留", "\n".join(v.summarize(one,1920,True)))
        self.assertTrue(v.parse_pi(LINE.replace("/0ms","/5ms"))[0][-1])
        with self.assertRaises(ValueError):
            v.matched(rows[::-1],LINE)
        rows[0]["height"] = 5
        self.assertIn("判定は保留", "\n".join(v.summarize(rows,1920,False)))

    def exercise(self, source, tracker):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            lines = v.run_vertical(collect,source,path,tracker,source.tell,source.clock)
            # Nothing new is printed between release and the real green cue.
            cues = source.messages[2:]
            self.assertEqual(len(cues), 24)
            for j, key in enumerate(v.IDS):
                self.assertIn("▶ 押す",cues[2*j])
                self.assertIn(key,cues[2*j])
                self.assertIn("■ 離す",cues[2*j+1])
            self.assertEqual(len(source.holds),12)
            self.assertTrue(all(1.55<=t<1.57 for t in source.holds))
            self.assertIn("Pi未照合",lines[0])
            rows,size = v.replay(path,LINE)
            result = v.save(path,rows,size,True)
            self.assertIn("有効 12/12",result[0],str(result))
            self.assertEqual(sum("指定方向 2/2" in s for s in result),4)
            html = (path/"matched.html").read_text()
            self.assertIn("V12",html)
            self.assertIn("<th>角速度区間 ms</th><th>保持区間 ms</th><th>保持の差 px</th>",html)
            self.assertIn("<td>42</td><td>1400</td>",html)
            with self.assertRaises(FileExistsError):
                v.save(path,rows,size,True)
            for r in rows:
                if tracker is not SyntheticTracker:
                    self.assertTrue(v.checked(r,"hold",size[0]),r["id"])
                    self.assertTrue(v.checked(r,"late",size[0]),r["id"])
                self.assertAlmostEqual(r["height"],np.sign(r["command"])*4*r["planned"],delta=.3)
                self.assertAlmostEqual(r["late"],0,delta=.3)

    def test_reference_gap_and_global_abort(self):
        def audited(drift):
            frames = view(20, 1.)
            for f in frames:
                # Each method has an independent origin. Only a change
                # relative to its own baseline must affect the check.
                fixed = f.y+3-(drift if f.t>=3.4 else 0)
                f.method = "local"
                f.candidates = (0.,f.y,.95,0.,fixed,.80)
            return frames

        for delta in (0, 1., 1.4):
            r = v.sample("V02",audited(delta),1920)
            self.assertAlmostEqual(r["hold_gap"],0)
            self.assertAlmostEqual(r["late_gap"],delta)
            self.assertEqual(v.checked(r,"late",1920),delta <= 1)
            self.assertEqual(r["height"],20)
            self.assertEqual(r["late"],1.)
            self.assertFalse(r["reason"])
        sparse = audited(0)
        for f in sparse:
            if f.t>3.50:
                f.candidates = (0.,f.y,.95,None,None,0)
        self.assertEqual(v.reference_gaps(sparse),(0.,None))
        raw = [v.sample(k,view(c/10),1920) for k,c in v.COMMAND.items()]
        line = "D1縦 " + " ".join(x+"中断" for x in LINE.split()[1:])
        flags = v.matched(raw,line)
        self.assertTrue(all(r["reason"] for r in flags))
        self.assertIn("十字右","".join(v.summarize(flags,1920,True)))
        self.assertEqual(sum("終盤 保留" in msg for msg in v.summarize(raw,1920,False)),4)

    def test_collection(self):
        self.exercise(Source(),SyntheticTracker)
        source = Source()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError,"離す合図"):
            v.run_vertical(collect,source,Path(tmp),SyntheticTracker,source.tell,
                           lambda: source.clock()+(.3 if source.holds else 0))

    @unittest.skipUnless(TRACKING, "pass --tracking for 1080p")
    def test_real_tracker(self):
        import cv2
        from adaptive import AdaptiveTracker
        from gyro_d1_tracking_test import background, rotate_view, overlays
        cv2.setNumThreads(2)
        bg = background(2026)
        cache = {}

        class Render(Source):
            def render(self, y):
                if y not in cache:
                    cache[y] = overlays(rotate_view(bg,90,0,y))
                return cache[y]

        self.exercise(Render(),AdaptiveTracker)

    @unittest.skipUnless(shutil.which("ruby"), "Ruby needed for Pi protocol")
    def test_pi_summary(self):
        script = """
require_relative 'test/gyro_d0_test'
puts GyroD0::Vertical::ORDER.join(',')
puts GyroD0::Vertical::LIMITS.join(',')
class EchoTest < D0Test
  def run
    @now = @id = 0
    data = {'current_layer_key'=>'up'}
    output = Log.new
    bridge = GyroD0::Bridge.new(GyroD0.options(['--vertical']), clock: -> { @now }, shared: -> { data }, log: output)
    ([false] + ([true]*110 + [false]*7)*12).each do |down|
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
        out = subprocess.run(["ruby","-e",script],cwd=ROOT,capture_output=True,text=True,check=True)
        for seq in (v.ORDER,v.LIMITS):
            self.assertIn(",".join(map(str,seq)),out.stdout.splitlines())
        self.assertIn("補正書込 36 件",out.stdout)
        line = next(s for s in out.stdout.splitlines() if s.startswith("D1縦 "))
        for key,n,ms,hold,reason in v.parse_pi(line):
            self.assertEqual((n,ms,reason),(v.LIMIT[key],v.LIMIT[key]*14,""))
            self.assertEqual(hold,(109-n)*14 if v.COMMAND[key] else 0)


if __name__ == "__main__":
    unittest.main()
