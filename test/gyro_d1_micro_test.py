"""Deterministic D1 micro tests. Optional --tracking uses 1080p synthetic scenes."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
import micro
from measure import collect
from low_strength import (label, matched_rows, parse_pi, replay, run_low,
                          sample, save, summarize)
from gyro_d1_low_test import view, LINE, T_LINE

PI = "D1微調整 " + " ".join(f"{k}={n}件/{14*n}ms" for k,n in zip(micro.IDS,micro.LIMITS))


def samples():
    return [sample(key,view(np.sign(cmd)*.59*n),1920)
            for key,cmd,n in zip(micro.IDS,micro.ORDER,micro.LIMITS)]


class MicroTest(unittest.TestCase):
    def test_trial_order_and_limits(self):
        self.assertEqual(label("M01"),"M01 補正なし 4件")
        self.assertEqual(label("M12"),"M12 左20 1件")
        self.assertEqual(sum(micro.LIMITS),56)
        self.assertEqual(sum(n for n,c in zip(micro.LIMITS,micro.ORDER) if c),40)
        for n in range(1,5):
            self.assertEqual([c for c,l in zip(micro.ORDER,micro.LIMITS) if l==n and c],
                             [20,-20,-20,20])
        for bad in (PI.replace("M09=1","M09=2"),PI.replace("M06","T06"),PI.replace("M01","M02"),
                    PI.replace("微調整","境界"),PI+" M21=4件/55ms",PI.replace("M20","M00")):
            with self.assertRaises(ValueError):
                parse_pi(bad)
        for other in (LINE,T_LINE):
            with self.assertRaises(ValueError):
                matched_rows(samples(),other)

    def test_measured_counts(self):
        rows = matched_rows(samples(),PI)
        lines,bound = summarize(rows,1920,True)
        self.assertEqual(bound,.75)
        self.assertTrue(any("1件　判定幅内" in s and "+0.59px" in s for s in lines))
        self.assertEqual(sum("左右で再現" in s for s in lines),3)
        self.assertTrue(any("2件　左右で再現" in s and "+1.18px" in s and "28〜28ms" in s for s in lines))
        rows[6]["move"] *= -1
        lines,_ = summarize(rows,1920,True)
        self.assertTrue(any("2件　ばらつきあり" in s and "右1/2・左2/2" in s for s in lines))
        for tag in ("2件/28ms時間上限","3件/0ms","3件/131ms","3件/?","3件/44ms中断"):
            checked = matched_rows(samples(),PI.replace("M04=3件/42ms","M04="+tag))
            self.assertTrue(checked[3]["reason"])
            self.assertTrue(any("3件　保留" in s for s in summarize(checked,1920,True)[0]))
        for key in ("M01","M06"):
            rows[micro.IDS.index(key)]["reason"] = "不足"
        lines,bound = summarize(rows,1920,True)
        self.assertIsNone(bound)
        self.assertFalse(any("左右で再現" in s for s in lines))

    def test_early_press(self):
        frames = view(1.2)
        for f in frames:
            if -.20 < f.t < 0:
                f.x = -1.
        self.assertTrue(sample("M07",frames,1920)["reason"])

    def test_report_fields(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=samples()
            save(root,rows,1920,1080)
            raw=(root/"report.html").read_bytes()
            save(root,matched_rows(rows,PI),1920,1080,matched=True)
            self.assertEqual(raw,(root/"report.html").read_bytes())
            html=(root/"matched.html").read_text()
            for s in ("強度20での微調整","書込件数","揺れ px","右 1件","左 4件","M19","対照 4件"):
                self.assertIn(s,html)
            with (root/"matched.csv").open() as f:
                parsed=list(csv.DictReader(f))
            self.assertEqual([int(r["planned_reports"]) for r in parsed],list(micro.LIMITS))
            self.assertTrue(all(r["planned_reports"]==r["reports"] for r in parsed))


def verify_tracking():
    import cv2
    from adaptive import AdaptiveTracker
    from gyro_d1_tracking_test import background, overlays, rotate_view

    class Source:
        def __init__(self):
            self.n=self.dropped=self.shift=self.origin=self.cue=0
            self.next_trial=iter(zip(micro.ORDER,micro.LIMITS))
            self.cache={}
            self.bg=background(2026)

        def tell(self,line):
            if "▶" in line:
                self.origin += self.shift
                cmd,n=next(self.next_trial)
                self.shift = np.sign(cmd)*n*.59
                self.cue=self.n

        def read(self,timeout):
            self.n+=1
            pos=self.origin + self.shift*min(1.,max(0.,self.n-self.cue-25)/2)
            if pos not in self.cache:
                self.cache[pos]=overlays(rotate_view(self.bg,90,-pos,0),moved=False)
            return self.n/60,20+self.n/60,self.cache[pos]

    cv2.setNumThreads(2)
    src=Source()
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        run_low(collect,src,root,AdaptiveTracker,src.tell,lambda:20+src.n/60,short=True)
        rows,size=replay(root,PI)
        lines=save(root,rows,*size,matched=True)
        errors=[abs(r["move"]-np.sign(r["command"])*micro.PLANNED[r["id"]]*.59)
                for r in rows if not r["reason"]]
        assert len(errors)==20 and max(errors)<.25
        assert sum("左右で再現" in s for s in lines)==3
        print("Synthetic only: n=%d, MAE %.3fpx, max %.3fpx"%(len(errors),np.mean(errors),max(errors)))


if __name__=="__main__":
    if sys.argv[1:]==["--tracking"]:
        verify_tracking()
    else:
        unittest.main()
