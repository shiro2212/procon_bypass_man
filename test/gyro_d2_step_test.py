"""One bounded trim relative to a latched plateau, with paired controls."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import tempfile
import unittest

from gyro_d2_pairs_test import Shift, TrimCamera, TrimLink, probes
from gyro_d2_shadow_test import frames
from latency import capture, replay
from pairs import OFFSETS, REFERENCE, STEP_ACTIVE
from shadow import simulate


class StepCamera(TrimCamera):
    def tell(self,msg):
        super().tell(msg)
        # All synthetic camera moves last six frames. Start the two long
        # pulses earlier so their neutral write also predates the plateau
        # by more than 100 ms. Test refusal with the original timing below.
        if "▶" in msg and self.events[-1]["count"]==12:
            for field in ("read_us","write_us"):
                self.events[-1][field]-=60000


class LocalStep(unittest.TestCase):
    def test_fixed_plan(self):
        self.assertEqual(OFFSETS,(10,-10,-10,10,10,-10)*2)
        self.assertEqual(STEP_ACTIVE,(2,4,5,7,9,12))
        for i in range(1,7):
            self.assertNotEqual(i in STEP_ACTIVE,i+6 in STEP_ACTIVE)
        for i in range(12):
            sign=1 if REFERENCE[i]>0 else -1
            for scale in (1.,1.4):
                seq=[replace(f,x=sign*f.x*scale) for f in frames()]
                result=simulate(seq,REFERENCE[i],offset=OFFSETS[i])
                self.assertEqual(result["residual"],OFFSETS[i])
                self.assertAlmostEqual(result["x"],sign*30*scale)
                self.assertEqual(result["decision"],"右" if OFFSETS[i]>0 else "左")
                seq[-1]=replace(seq[-1],x=800)
                self.assertEqual(simulate(seq,REFERENCE[i],offset=OFFSETS[i]),result)

    def test_reject(self):
        for changes,why in ((dict(reason="disagreement"),"不一致"),
                            (dict(received=20.),"受信間隔"),(dict(quality=.1),"追跡")):
            seq=frames()
            seq[73]=replace(seq[73],**changes)
            errors=[]
            self.assertIsNone(simulate(seq,30,offset=10,failures=errors))
            self.assertIn(why,errors[0])
        errors=[]
        self.assertIsNone(simulate([replace(f,x=0) for f in frames()],30,offset=10,failures=errors))
        self.assertIn("780ms",errors[0])

    def test_modes(self):
        for conflict in ("taps","targets","gate_test","trim_test","trim_pairs","shadow"):
            with self.assertRaises(ValueError):
                capture(None,None,None,None,None,trim_step=True,**{conflict:True})

    def test_stop_too_recent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam=TrimCamera()
            link=TrimLink(cam)
            capture(link,Path(tmp),cam,lambda im:Shift(im,cam,link),cam.tell,cam.clock,trim_step=True)
            self.assertEqual(set(link.sent),set(STEP_ACTIVE)-{5,12})

    def test_live_step_and_replay(self):
        for fresh in (True,False):
            with self.subTest(fresh=fresh),tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)
                cam=StepCamera()
                cam.fresh=fresh
                link=TrimLink(cam)
                lines=capture(link,d,cam,lambda im:Shift(im,cam,link),cam.tell,cam.clock,trim_step=True)
                self.assertEqual(lines,replay(d)[1])
                self.assertEqual(cam.trials,12)
                self.assertEqual(sum("まもなく" in m for m in cam.messages),1)
                self.assertEqual(sum("静止位置から" in m for m in cam.messages),12)
                self.assertEqual(set(link.sent),set(STEP_ACTIVE) if fresh else set())
                self.assertEqual(len(link.indices),12)
                path=d/"timing.json"
                data=json.loads(path.read_text())
                data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
                path.write_text(json.dumps(data))
                evaluated,summary=replay(d)
                with (d/"step.csv").open() as f:
                    records=list(csv.DictReader(f))
                self.assertEqual([int(row["offset_px"]) for row in records],list(OFFSETS))
                for i,row in enumerate(records):
                    self.assertEqual(row["ready"],str(fresh))
                    self.assertEqual(row["arm"],"enabled" if i+1 in STEP_ACTIVE else "control")
                    if fresh:
                        self.assertEqual(float(row["target_px"]),REFERENCE[i]+OFFSETS[i])
                        self.assertEqual(evaluated[i]["improvement_px"],2. if i+1 in STEP_ACTIVE else 0.)
                    else:
                        self.assertTrue(row["reason"])
                if not fresh:
                    self.assertIn("実書込と対照の比較 0/6組"," ".join(lines))
                    continue
                report=" ".join(summary)
                self.assertIn("実書込と対照の比較 6/6組",report)
                self.assertIn("平均 +2.00px",report)
                checks=data["step_checks"]
                self.assertEqual(len(checks),12)
                for change in ({"trim_step_px":[-10]*12},{"trim_pairs":[1,2,3,4,5,6]},
                               {"step_checks":{}},{"shadow_px":[10]*12},
                               {"step_checks":dict(checks,P02=dict(checks["P02"],ok=False))},
                               {"forward":dict(data["forward"],P01=data["forward"]["P02"])},
                               {"step_checks":dict(checks,P01=dict(checks["P01"],time=1e6))}):
                    path.write_text(json.dumps(dict(data,**change)))
                    with self.assertRaises(ValueError):
                        replay(d)
                path.write_text(json.dumps(dict(data,step_checks=dict(checks,P01=dict(checks["P01"],ok=False)))))
                self.assertIn("実書込と対照の比較 5/6組"," ".join(replay(d)[1]))


if __name__=="__main__":
    unittest.main()
