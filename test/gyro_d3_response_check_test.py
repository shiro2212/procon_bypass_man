"""Synthetic horizontal distributions only. No recordings or hardware required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import response_check as check
from selection import Detection


def box(x,y=510):
    return Detection(x,y,69,100,.92)


class ResponseTest(unittest.TestCase):
    def test_quantized_horizontal_targets_and_axis_guards(self):
        label = (800,510,100)
        for d in (1,-1):
            self.assertEqual(check.transfer(label,box(800),box(800),d),(96,96))
            self.assertEqual(check.transfer(label,box(800),None,d),(96,None))
            self.assertEqual(check.transfer(label,box(800),box(800,519),d),(96,None))
            self.assertEqual(check.transfer(label,box(800,519),box(800),d),(None,None))
        self.assertEqual(check.transfer(label,box(803),box(800),1),(104,96))
        self.assertEqual(check.transfer(label,box(803),box(800),-1),(88,96))
        for target in ((29,0),(46,0),(-36,0),(36,-9),None):
            self.assertIsNone(check.command(target,1))

    def test_ambiguous_centers_are_excluded(self):
        labels = {0:[[800,510,100],[520,510,100]],1:[]}
        images = [(i,np.zeros((540,960,3),np.uint8)) for i in labels]
        data = [[box(800),box(810),box(520)],[]]
        with patch.object(check.projection.evaluate,"read_labels",return_value=labels), \
                patch.object(check.projection.evaluate,"frames",return_value=images), \
                patch.object(check.projection,"detect",side_effect=data), \
                patch.object(check.projection.geometry,"align",return_value=box(523)) as fit:
            total,rows = check.cases(None,None)
        self.assertEqual((total,rows),(2,{1:[(96,104)],-1:[(96,88)]}))
        fit.assert_called_once()
        self.assertEqual(fit.call_args.args[0].shape,(1080,1920,3))

    def test_anchors_keep_sides_separate_and_reject_failed_rows(self):
        low = check.history.low_strength
        groups = {k:[SimpleNamespace(pts=i)] for i,k in enumerate(low.IDS)}
        pi = "D1低強度 "+" ".join(f"{k}=12件/160ms" for k in low.IDS)
        run = [dict(count=12,end="timeout",reason="",duration_ms=160,stop_to_last_ms=80,
                    sync_half_ms=1,endpoint_px=abs(x)+(1 if x>0 else -1)) for x in check.history.PLAN]
        run[4]["end"] = "release"

        def sample(k, frames, width):
            cmd = low.COMMAND[k]
            return dict(id=k,command=cmd,move=cmd*.30 if cmd>0 else cmd*.35,
                        jitter=0.,reason="",trace=[])

        with patch.object(check.history,"sessions",return_value=[run]), \
                patch.object(low,"sample",side_effect=sample), \
                patch.object(low,"read_groups",return_value=(groups,(1920,1080))):
            self.assertEqual(check.anchors([],"x",pi.replace("L02=12","L02=9")),
                             {80:{1:[24],-1:[28,28]},160:{1:[61],-1:[59,59]}})
            for line in (pi.replace("L02=12","L02=9").replace("L20=12","L20=9"),
                         pi.replace("L01","L05")):
                with self.assertRaises(ValueError):
                    check.anchors([],"x",line)
            run[10]["sync_half_ms"] = 5
            with self.assertRaises(ValueError):
                check.anchors([],"x")

    def test_only_common_cases_are_combined_without_pooling(self):
        samples = {80:{1:[30,24],-1:[25]},160:{1:[60],-1:[60]}}
        rows = {1:[(96,104),(96,None),(None,96)], -1:[(None,None)]}
        text = "\n".join(check.report(4,rows,samples))
        self.assertIn("Pi件数未照合",text)
        self.assertIn("従来2 輪郭2　共通1",text)
        self.assertIn("96の推定 28.80～36.00px",text)
        self.assertIn("従来　5px以内 1/2",text)
        self.assertIn("輪郭　5px以内 2/2",text)
        self.assertIn("輪郭　5px以内 1/1",text)
        self.assertNotIn("5px以内",text.split("左 正解")[-1])


if __name__ == "__main__":
    unittest.main()
