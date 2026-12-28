"""Offline verification of fixed 3-report replication and optional early metrics."""
from pathlib import Path
import csv
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
import repeat_three as rep
from low_strength import label, matched_rows, parse_pi, replay, run_low, sample, save, summarize
from measure import collect
from gyro_d1_low_test import Estimate, Source, view
from gyro_d1_micro_test import PI as MICRO_PI

LINE = "D1反復 " + " ".join(f"{key}=3件/40ms" for key in rep.IDS)


def screen():
    return [sample(key, view(np.sign(cmd)*1.75), 1920) for key,cmd in zip(rep.IDS,rep.ORDER)]


class RepeatSource(Source):
    commands = rep.ORDER

    def response(self, cmd):
        return 2 if cmd>0 else -1 if cmd<0 else 0


class RepeatTest(unittest.TestCase):
    def test_order_and_line(self):
        self.assertEqual(label("R01"), "R01 補正なし 3件")
        self.assertEqual(label("R03"), "R03 左20 3件")
        for i in range(0,20,5):
            block=rep.ORDER[i:i+5]
            self.assertEqual(block[0],0)
            self.assertEqual(sorted(block),[-20,-20,0,20,20])
        for bad in (LINE.replace("R01","M01"),LINE.replace("R02","R03"),LINE.replace("反復","微調整"),
                    LINE.replace("3件","4件",1),LINE[:-3]):
            with self.assertRaises(ValueError):
                parse_pi(bad)
        for token in ("0件/?不足","3件/0ms","3件/131ms","2件/94ms時間上限","3件/39ms中断"):
            self.assertTrue(parse_pi(LINE.replace("R02=3件/40ms","R02="+token))[1][3])
        with self.assertRaises(ValueError):
            matched_rows(screen(), MICRO_PI)

    def test_missing_and_boundary(self):
        rows=screen()
        for i,val in ((1,1.),(4,2.),(7,.9999),(8,2.0001)):
            self.assertGreater(rows[i]["command"],0)
            rows[i]["move"]=val
        lines,_=summarize(rows,1920)
        self.assertTrue(any("右　有効 8/8" in s and "1〜2px 6/8" in s for s in lines))
        rows[2]["reason"]="中断"
        self.assertTrue(any("左　有効 7/8" in s for s in summarize(rows,1920)[0]))
        rows[0]["reason"]=rows[5]["reason"]="不足"
        lines,bound=summarize(rows,1920)
        self.assertIsNone(bound)
        self.assertFalse(any("判定幅超" in s for s in lines))

    def test_directional_step_and_return(self):
        frames=view(-.5)
        for f in frames:
            if .4 <= f.t <= .6:
                f.x=2.
        r=sample("R03",frames,1920)
        data=rep.scan(r)
        self.assertEqual(data["early_peak"],2.)
        self.assertEqual(data["peak_minus_end"],1.5)
        self.assertEqual(data["max_step"],2.)
        rows=screen()
        rows[2]=r
        self.assertTrue(any("終点は判定幅内　R03" in s for s in summarize(rows,1920)[0]))
        for defect in ("missing","gap","late","reverse"):
            bad=r["trace"].copy()
            if defect=="missing":
                bad[57]=(bad[57][0],None)
            if defect=="gap":
                del bad[58]
            if defect=="late":
                bad=bad[:60]
            if defect=="reverse":
                bad.reverse()
            self.assertIsNone(rep.scan(dict(r,trace=bad))["max_step"])
        self.assertIsNone(rep.scan(dict(r,reason="中断"))["early_peak"])

    def test_full_run(self):
        src=RepeatSource()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            run_low(collect,src,root,Estimate,src.tell,lambda:30+src.n/60,three=True)
            rows,size=replay(root,LINE)
            self.assertEqual([r["command"] for r in rows],list(rep.ORDER))
            with self.assertRaises(ValueError):
                replay(root,MICRO_PI)
            lines=save(root,rows,*size,matched=True)
            self.assertIn("20/20",lines[0])
            self.assertTrue(any("16/16" in s for s in lines))
            with (root/"matched.csv").open() as f:
                report=list(csv.DictReader(f))
            self.assertTrue(all(r["reports"]==r["planned_reports"]=="3" for r in report))
            self.assertEqual(float(report[1]["early_peak"]),2.)
            self.assertIn("最大差分",(root/"matched.html").read_text())


if __name__=="__main__":
    unittest.main()
