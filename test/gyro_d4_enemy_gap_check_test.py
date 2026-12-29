"""Controlled missing-frame benchmark using synthetic detections and frames."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
import enemy_gap_check as check


def frames(n):
    for i in range(n):
        yield i,i/60,i


def baseline(path,n,*,ids=(1,),omit=(),shift=0):
    with path.open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow("frame pts id score x1 y1 x2 y2 confirmed".split())
        for i in range(n):
            for k in ids:
                if i not in omit:
                    x = 100*k+4*i+(shift if i>4 else 0)
                    writer.writerow([i,i/60,k,.9,x-12,180,x+12,220,int(i>=2)])


def move(previous,image,box,expected):
    x,y,u,v = box
    return x+3,y,u+3,v


class GapCheckTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"tracks.csv"
        for name in ("Bridge","teammate","expected"):
            p = patch.object(check,name)
            setattr(self,name,p.start())
            self.addCleanup(p.stop)
        self.teammate.return_value = False
        self.expected.side_effect = lambda path,t:path[-1][1:]
        self.advance = self.Bridge.return_value.advance
        self.advance.side_effect = move

    def test_uses_only_estimated_path_after_anchor(self):
        baseline(self.path,9,shift=60)
        report = check.evaluate(frames(9),self.path)
        self.assertEqual(report["windows"],1)
        self.assertEqual([call.args[:2] for call in self.advance.call_args_list],
                         [(4,5),(5,6),(6,7)])
        self.assertEqual([call.args[3] for call in self.advance.call_args_list],
                         [(116,200),(119,200),(122,200)])
        for i in range(1,4):
            result = report["steps"][str(i)]
            self.assertEqual(result["bridge"]["median_px"],60+i)
            self.assertEqual(result["hold"]["median_px"],60+4*i)
            self.assertEqual(result["within_20px"],0)
            self.assertEqual(result["improved"],1)

    def test_non_overlapping_windows_per_id(self):
        baseline(self.path,13,ids=(1,2))
        report = check.evaluate(frames(13),self.path)
        self.assertEqual((report["windows"],report["ids"]),(4,2))
        self.assertEqual(self.Bridge.call_count,4)
        self.assertEqual(self.advance.call_count,12)
        self.assertEqual(report["steps"]["3"]["within_20px"],4)

    def test_rejection_or_failure_never_restarts_in_gap(self):
        baseline(self.path,9)
        for veto in (False,True):
            with self.subTest(veto=veto):
                self.advance.reset_mock()
                self.advance.side_effect = lambda *a:move(*a) if veto or a[1]==5 else None
                self.teammate.side_effect = lambda im,box:veto and im==6
                report = check.evaluate(frames(9),self.path)
                self.assertEqual(self.advance.call_count,2)
                self.assertEqual(report["steps"]["1"]["tracked"],1)
                for i in ("2","3"):
                    row = report["steps"][i]
                    self.assertEqual((row["attempted"],row["tracked"]),(1,0))
                    self.assertIsNone(row["hold"])
                    self.assertIsNone(row["bridge"])

    def test_requires_unbroken_history_and_post_measurement(self):
        for omit in ((0,),(3,),(7,),(8,)):
            baseline(self.path,9,omit=omit)
            self.assertEqual(check.evaluate(frames(9),self.path)["windows"],0)
        self.Bridge.assert_not_called()

    def test_rejects_incomplete_and_misaligned_source(self):
        baseline(self.path,9)
        with self.assertRaises(ValueError):
            check.evaluate(frames(8),self.path)
        with self.assertRaises(ValueError):
            check.evaluate([(0,.025,0)],self.path)


if __name__=="__main__":
    unittest.main()
