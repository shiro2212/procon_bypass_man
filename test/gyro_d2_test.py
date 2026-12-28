"""No hardware. A synthetic pair of clock-synchronized D1 and D2 trials."""
import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples" / name) for name in ("gyro_d2","gyro_d1")]
from gyro_d1_latency_test import Camera, FakeLink, Tracker, probes
from latency import capture, replay as d1_replay
from measure import Frame
from pending import Calibration, Snapshot, estimate, observed
from replay import evaluate, summarize
from targets import PLAN, score


class FullCamera(Camera):
    def __init__(self, shift=0):
        super().__init__()
        self.shift = shift

    def clock(self):
        return super().clock() + self.shift

    def read(self, timeout):
        pts, received, image = super().read(timeout)
        return pts, received, np.broadcast_to(image[0,0],(1080,1920))


class Scaled(Tracker):
    def __init__(self, image, cam):
        super().__init__(image)
        self.step = abs(PLAN[cam.trials])/24

    def measure(self,image):
        dx,y,q = super().measure(image)
        return dx*self.step,y,q


class FullLink(FakeLink):
    def snapshot(self,initial,taps=False):
        info = super().snapshot(initial)
        if initial:
            self.stops = taps
        elif self.stops:
            for e in info["events"]:
                stop=e["write_us"] + 14000*e["count"]
                e.update(last_us=stop-15000,stop_us=stop,end="timeout",
                         release_read_us=stop+100000,release_us=stop+101000)
        return info


class PredictionTest(unittest.TestCase):
    def setUp(self):
        self.cal = Calibration(2.,.1,1/60)
        self.snap = Snapshot(1.,1.08,1.075,1.08,0.,160)

    def test_pending_once_and_sign(self):
        for sign in (1,-1):
            snap = replace(self.snap,strength=sign*160)
            result = estimate(self.cal,snap)
            self.assertAlmostEqual(result["delay"], sign*25.6)
            self.assertEqual(estimate(self.cal,snap),result)
            later = replace(snap,received_s=1.13,now_s=1.133,visible_px=sign*12.)
            self.assertAlmostEqual(estimate(self.cal,later)["duration"], sign*13.6)
            self.assertAlmostEqual(estimate(self.cal,later)["delay"], sign*.033333333333*320)
            settled = replace(snap,received_s=1.18,now_s=1.182,visible_px=sign*26)
            self.assertEqual(estimate(self.cal,settled)["delay"],0)
            self.assertEqual(estimate(self.cal,settled)["duration"],0)

    def test_reject(self):
        for bad in (dict(visible_px=float("nan")),dict(visible_px=-2),dict(received_s=1.1),
                    dict(strength=20),dict(now_s=1.05),dict(received_s=1.04),dict(start_s=1.09)):
            with self.assertRaises(ValueError):
                estimate(self.cal,replace(self.snap,**bad))

    def test_prefix(self):
        def frame(j):
            return Frame(j/60,1+j/60,0,0,1,0,j/60)
        seq = [frame(j) for j in range(-36,1)]
        for x in (10,-40):
            # Changing a future observation cannot change the prediction.
            self.assertEqual(observed(seq+[replace(frame(1),x=x)],1.001,1.002,1/60),(1,0))
        for lo,hi in ((.999,1.001),(1.04,1.041),(1.,1.005)):
            with self.assertRaises(ValueError):
                observed(seq,lo,hi,1/60)
        for bad in (dict(quality=.1),dict(method="lost"),dict(reason="disagreement"),
                    dict(dropped=1),dict(y=3),dict(x=float("inf"))):
            with self.assertRaises(ValueError):
                observed(seq[:-1]+[replace(seq[-1],**bad)],1.001,1.002,1/60)

    def test_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, test = Path(tmp)/"ref",Path(tmp)/"test"
            for i,folder in enumerate((ref,test)):
                folder.mkdir()
                cam=FullCamera(i*60)
                lines=capture(FullLink(cam),folder,cam,lambda im:Scaled(im,cam),cam.tell,
                              cam.clock,targets=bool(i))
                rows,again=d1_replay(folder)
                self.assertEqual(again,lines)
                # Synthetic camera time advances much faster than the clock
                # thread. Supply the missing 3 s probe batches in both runs.
                path=folder/"timing.json"
                data=json.loads(path.read_text())
                data["middle"]=[r for sec in range(3,41,3) for r in probes(100+60*i+sec)]
                path.write_text(json.dumps(data))
                rows,lines=d1_replay(folder)
            self.assertIn("12/12",lines[0])
            self.assertEqual(sum("目標 " in m for m in cam.messages),12)
            self.assertEqual(sum("■" in m for m in cam.messages),12)
            self.assertFalse(any("すぐ離す" in m for m in cam.messages))
            data=json.loads((test/"timing.json").read_text())
            self.assertEqual(tuple(data["targets_px"]),PLAN)
            self.assertTrue(all(abs(s["error_px"]) < .001 for s in score(rows,data)))
            cal,items,idle=evaluate(ref,test)
            self.assertEqual(len(items),36)
            self.assertGreaterEqual(sum(not i["reason"] for i in items),24)
            self.assertIn("セッション全体は保留","".join(summarize(cal,items,1)))
            rows[0]["end"]="release"
            rows[1]["count"]=1
            self.assertEqual(sum(bool(s["reason"]) for s in score(rows,data)),2)
            data["targets_px"][1]=30
            with self.assertRaises(ValueError):
                score(rows,data)
            with self.assertRaises(ValueError):
                evaluate(test,test)

    def test_abort_preflight(self):
        for cam,bad,why in ((Camera(),0,"1920"),(FullCamera(),1,"USB")):
            with tempfile.TemporaryDirectory() as tmp,self.assertRaisesRegex(ValueError,why):
                capture(FullLink(cam,(bad,bad)),Path(tmp),cam,Tracker,cam.tell,cam.clock,targets=True)
            self.assertEqual(cam.trials,0)


if __name__ == "__main__":
    unittest.main()
