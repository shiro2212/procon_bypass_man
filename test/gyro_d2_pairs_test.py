"""Policy and matched data checks. Synthetic timestamps and USB events only."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from gyro_d2_trim_test import TrimCamera, TrimLink, Scaled, probes
from latency import capture, replay
from pairs import ACTIVE, PLAN, early

class Shift(Scaled):
    def __init__(self,im,cam,link):
        super().__init__(im,cam)
        self.index=cam.trials+1
        self.cam,self.link=cam,link

    def measure(self,image):
        dx,y,q=super().measure(image)
        if self.cam.frame-self.cam.cue>39 and self.index in self.link.sent:
            dx+=-2 if self.link.sent[self.index][0]=="R" else 2
        return dx,y,q


class PairTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(PLAN,(37,-37,52,-52,68,-68)*2)
        self.assertEqual(ACTIVE,(1,4,5,8,9,12))
        self.assertEqual(sum(i<=6 for i in ACTIVE),3)
        for i in range(1,7):
            self.assertNotEqual(i in ACTIVE,i+6 in ACTIVE)

    def test_capture_and_audit(self):
        for fresh in (True,False):
            with self.subTest(fresh=fresh),tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp)
                cam=TrimCamera()
                cam.fresh=fresh
                link=TrimLink(cam)
                lines=capture(link,dest,cam,lambda im:Shift(im,cam,link),cam.tell,cam.clock,trim_pairs=True)
                self.assertEqual(cam.trials,12)
                self.assertEqual(lines,replay(dest)[1])
                self.assertEqual(set(link.sent),{1,4,8,9} if fresh else set())
                self.assertEqual(len([m for m in cam.messages if "右37px" in m]),2)
                self.assertEqual(len([m for m in cam.messages if "左68px" in m]),2)
                with (dest/"pairs.csv").open(encoding="utf-8-sig") as stream:
                    records=list(csv.DictReader(stream))
                    self.assertEqual(len(records),12)
                    self.assertEqual(sum(r["delivery"]=="対照" for r in records),6)
                path=dest/"timing.json"
                data=json.loads(path.read_text())
                data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
                path.write_text(json.dumps(data))
                rows,report=replay(dest)
                self.assertEqual([i for i in range(1,13) if rows[i-1]["arm"]=="enabled"],list(ACTIVE))
                text=" ".join(report)
                if fresh:
                    self.assertIn("実書込と対照の比較 4/6組",text)
                    self.assertIn("終点の縮小量の差  平均 +2.00px",text)
                    self.assertIn("中央値 +2.00px（4組）",text)
                    self.assertEqual(rows[0]["delta_gz"],-60)
                    self.assertEqual(rows[3]["delta_gz"],60)
                else:
                    self.assertIn("実書込と対照の比較 0/6組",text)
                    self.assertNotIn("中央値",text)
                for field,value in (("trim_pairs",list(reversed(ACTIVE))),("shadow_px",[30]*12)):
                    path.write_text(json.dumps(dict(data,**{field:value})))
                    with self.assertRaises(ValueError):
                        replay(dest)
                if fresh:
                    data["forward"]["P02"]=data["forward"]["P01"]
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError,"対照"):
                        replay(dest)
                    del data["forward"]["P02"]
                    data["pi"]["events"][1]["gate_dir"]="R"
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError,"対照"):
                        replay(dest)

    def test_modes(self):
        for name in ("targets","taps","gate_test","trim_test","shadow"):
            with self.assertRaises(ValueError):
                capture(None,None,None,None,None,trim_pairs=True,**{name:True})

    def test_insufficient(self):
        self.assertIsNone(early([],{"frame":1.0}))


if __name__=="__main__":
    unittest.main()
