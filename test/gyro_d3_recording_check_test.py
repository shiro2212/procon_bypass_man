"""Only temporary calibration cards and numerical controller fixtures."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gyro_d2_diagnostics_test import fixture
from rehearse import chart
import recording_check as check


def frames(n=24, dx=30, freeze=0, fps=60):
    image = chart(dx,-20)
    for i in range(n):
        image[120:131,80:91] = max(0,i-freeze)
        yield i/fps,image


class RecordingCheckTest(unittest.TestCase):
    def test_logs_filtered_and_verdict_not_upgraded(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for name, obj in (("d2-point-a/0001",fixture(trial=1)),
                              ("d2-point-a/0002",fixture(n=58)),
                              ("d2-point-b",fixture(profile="precision", startup=1)),
                              ("d2-point-c/0003",fixture()), ("d2-point-d",{}),
                              ("unrelated",fixture()), ("d2-point-f/hidden",fixture())):
                p = root/name
                p.mkdir(parents=True)
                (p/"point.json").write_text(json.dumps(obj))
            (root/"d2-point-sym").symlink_to(root/"unrelated")
            lines = check.point_lines(root)
            self.assertIn("5件　範囲内 1　範囲外 0　参考 1　中断 1　形式・照合不良 2",lines[0])
            self.assertTrue(any("precision 参考の保持 1件" in s for s in lines))
            self.assertTrue(any("standard 中断の保持 1件" in s for s in lines))
            self.assertTrue(any("差の中央値 -6.00px" in s for s in lines))

    def test_fair_scoring_and_negatives(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            labels = root/"labels.json"
            labels.write_text('{"0":[[990,520,102],[1200,610,102]],"1":[]}')
            self.assertTrue(cv.imwrite(str(root/"a.jpg"),chart(30,-20)))
            self.assertTrue(cv.imwrite(str(root/"b.jpg"),np.zeros((1080,1920,3),np.uint8)))
            rows = check.score_views(root, labels)
            self.assertEqual(len(rows),3)
            more = check.score_views(root, labels, compare=True)
            self.assertEqual(len(more),7)
            self.assertEqual({name:more[name] for name in rows},rows)
            self.assertIn("輪郭・上限4px",more)
            self.assertEqual([r.index for r in more["輪郭＋横向き＋形状"]],[0,1])
            for line in check.score_lines(rows)[1:]:
                self.assertIn("TP=1 FP=0 FN=1",line)
                self.assertIn("5px以内 1/2",line)
                self.assertIn("負例 1枚中 誤検出あり 0枚",line)

    def test_local_file_and_no_path_in_error(self):
        with TemporaryDirectory() as d, patch.object(cv,"VideoCapture") as capture:
            out = StringIO()
            with redirect_stdout(out):
                code = check.main(["--logs",d,"--video",str(Path(d)/"private.mp4")])
            self.assertEqual(code,1)
            self.assertNotIn(d,out.getvalue())
            capture.assert_not_called()

    def test_picker_never_runs_filename(self):
        with patch.object(check.sys,"platform","darwin"), patch.object(check.subprocess,"run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "/recordings/a ;test.mov\n"
            self.assertEqual(str(check.pick_movie()),"/recordings/a ;test.mov")
            self.assertEqual(run.call_args.args[0][:2],["/usr/bin/osascript","-e"])
            self.assertNotIn("test.mov",str(run.call_args))
            run.return_value.returncode = 1
            with self.assertRaises(ValueError):
                check.pick_movie()

    def test_both_profiles_same_seed_and_no_truth(self):
        item = dict(start=18,state="one",stable_ms=100,pick=None)
        result = dict(counts={"one":2},rows=[item,item],complete_windows=2,window_frames=24,fps=60)
        with patch.object(check,"scan",return_value=result), patch.object(check,"movie_seed") as seed, \
                patch.object(check,"run",side_effect=[dict(final_px=None),dict(final_px=5.4)]) as simulate:
            lines = check.movie_lines("unused",18,2,1)
            seed.assert_called_once_with("unused",18,24)
            self.assertEqual([c.args for c in simulate.call_args_list],
                             [(seed.return_value,"standard"),(seed.return_value,"precision")])
            self.assertIn("standard 停止",lines[-1])
            self.assertIn("precision 5.40px",lines[-1])
            self.assertIn("採点しません",lines[3])

    def test_picker_resumes_even_if_previous_scanner_blocked(self):
        count, row = check.inspect_both(frames(freeze=4),60,100)
        self.assertEqual(count,24)
        self.assertEqual(row["state"],"blocked")
        self.assertEqual(row["pick"]["frame"],109)
        self.assertAlmostEqual(row["pick"]["dx"],30,delta=1)
        self.assertAlmostEqual(row["pick"]["dy"],-20,delta=1)

    def test_gap_freeze_or_two_stage_not_advertised_as_pick(self):
        for args in (dict(fps=30),dict(freeze=24),dict(dx=100)):
            _, row = check.inspect_both(frames(**args),60,0)
            self.assertIsNone(row["pick"])
        self.assertEqual(row["state"],"two")
        stream = ((t if i<4 else t+.05,a) for i,(t,a) in enumerate(frames(n=8)))
        self.assertIsNone(check.inspect_both(stream,60,0)[1]["pick"])

    def test_early_pick_counts_once_exclude_partial_tail_and_reset_history(self):
        with TemporaryDirectory() as d, patch.object(cv,"VideoCapture") as capture:
            path = Path(d)/"movie.mov"
            path.touch()
            cap = capture.return_value
            def packet():
                for i,(pts,img) in enumerate(frames(n=55)):
                    cap.get.return_value = pts*1000
                    if 24<=i<48:
                        img[120:131,80:91] = 77
                    yield True,img
                yield False,None
            cap.get.return_value = 60
            cap.read.side_effect = packet()
            lines = check.movie_lines(path,0,3,0)
            self.assertIn("2/3",lines[0])
            self.assertIn("1/2区間（50.0%）",lines[2])
            self.assertIn("初回PICK フレーム #4　X+",lines[-1])
            self.assertEqual(cap.read.call_count,56)
            cap.release.assert_called_once()


if __name__ == "__main__":
    cv.setNumThreads(2)
    unittest.main()
