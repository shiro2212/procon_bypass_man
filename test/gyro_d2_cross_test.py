"""Bidirectional calibration with simulated USB timestamps and frames only."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from gyro_d2_step_test import StepCamera, TrimCamera, TrimLink, Shift, probes, capture, replay, REFERENCE
from cross import ACTIVE, OFFSETS


class Response(Shift):
    def measure(self,image):
        dx,dy,q=super().measure(image)
        i=self.index-1
        if self.cam.frame-self.cam.cue>39 and self.index in self.link.sent:
            if REFERENCE[i]*OFFSETS[i]<0:
                # Reverse-direction commands produce one pixel of wrong-way
                # motion here. Sign must survive left and right projections.
                dx+=3 if OFFSETS[i]>0 else -3
        return dx,dy,q


class CrossTest(unittest.TestCase):
    def run_trial(self,d,cam,tracker=Response):
        link=TrimLink(cam)
        lines=capture(link,d,cam,lambda im:tracker(im,cam,link),cam.tell,cam.clock,trim_cross=True)
        self.assertEqual(lines,replay(d)[1])
        path=d/"timing.json"
        data=json.loads(path.read_text())
        data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
        path.write_text(json.dumps(data))
        return link,data

    def test_modes(self):
        for opt in ("targets","shadow","gate_test","trim_test","trim_pairs","trim_step","taps"):
            with self.assertRaises(ValueError):
                capture(None,None,None,None,None,trim_cross=True,**{opt:True})

    def test_projection_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            cam=StepCamera()
            link,data=self.run_trial(d,cam)
            self.assertEqual(len(link.sent),12)
            self.assertEqual(set(link.sent),set(ACTIVE))
            self.assertEqual(sum("▶" in m for m in cam.messages),12)
            with (d/"cross.csv").open() as fd:
                self.assertEqual(len(list(csv.DictReader(fd))),12)
            rows,lines=replay(d)
            self.assertIn("短時間の移動量  比較成立 6/6組",lines)
            self.assertIn("終点の縮小量  比較成立 6/6組",lines)
            for i,r in enumerate(rows):
                self.assertEqual(OFFSETS[i],-OFFSETS[(i+6)%12])
                self.assertEqual(r["delta_gz"],-6*OFFSETS[i])
                self.assertEqual(r["short_px"],2 if r["arm"]=="順" else -1)
                self.assertEqual(r["short_contrast_px"],3)
                self.assertEqual(r["end_contrast_px"],3)
            for half in (rows[:6],rows[6:]):
                self.assertEqual(sum(r["arm"]=="逆" for r in half),3)
            for change in (dict(trim_cross=True),dict(trim_step_px=list(reversed(OFFSETS))),
                           dict(trim_pairs=[1,2]),dict(step_checks={}),dict(trim_cross=0)):
                (d/"timing.json").write_text(json.dumps(dict(data,**change)))
                with self.assertRaises(ValueError):
                    replay(d)
            del data["trim_cross"]
            (d/"timing.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                replay(d)

    def test_late_loss_does_not_mask_early_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            link,data=self.run_trial(d,StepCamera())
            p=d/"frames.csv"
            with p.open() as stream:
                saved=list(csv.DictReader(stream))
            for delay,count in ((1.,6),(.185,5)):
                frames=[r.copy() for r in saved]
                t=data["observations"]["P01"]["frame"]+delay
                next(r for r in frames if float(r["received_mono_s"])>=t)["method"]="lost"
                with p.open("w",newline="") as stream:
                    w=csv.DictWriter(stream,fieldnames=list(frames[0]))
                    w.writeheader()
                    w.writerows(frames)
                rows,lines=replay(d)
                self.assertTrue(rows[0]["reason"])
                self.assertIn(f"短時間の移動量  比較成立 {count}/6組",lines)
                self.assertIn("終点の縮小量  比較成立 5/6組",lines)

    def test_stale_camera_and_premature_stop(self):
        for stale in (True,False):
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)
                cam=StepCamera() if stale else TrimCamera()
                cam.fresh=not stale
                link,data=self.run_trial(d,cam)
                self.assertEqual(set(link.sent),set() if stale else set(ACTIVE)-{5,6,11,12})
                rows,lines=replay(d)
                self.assertIn(f"短時間の移動量  比較成立 {0 if stale else 4}/6組",lines)
                for i,r in enumerate(rows,1):
                    if i not in link.sent:
                        self.assertNotIn("short_px",r)
                        self.assertTrue(r["short_reason"])


if __name__=="__main__":
    unittest.main()
