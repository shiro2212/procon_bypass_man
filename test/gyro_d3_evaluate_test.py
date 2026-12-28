"""Generated JPEGs and coordinates only. No private frames, camera, or controller."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import evaluate as ev
from selection import Detection


def jpg(value=0, shape=(540, 960, 3)):
    return cv.imencode(".jpg", np.full(shape, value, np.uint8))[1].tobytes()


class MatchingTest(unittest.TestCase):
    def test_distance_height_gates_and_single_use(self):
        g = [[400, 400, 100]]
        for h in (65, 150):
            self.assertEqual(ev.match(g, [(409, 412, h)]), (15.,))
        self.assertEqual(ev.match(g, [(409, 412.1, 100), (400, 400, 64.99), (400, 400, 150.1)]), ())
        self.assertEqual(ev.match(g, [(405, 400, 100), (401, 400, 100)]), (1.,))
        self.assertEqual(ev.match(g*2, [(400, 400, 100)]), (0.,))
        self.assertEqual(ev.match([(400, 400, 50)], [(408, 400, 50)]), (8.,))

    def test_maximize_count_before_minimizing_total_error(self):
        g = [(400, 400, 100), (415, 400, 100)]
        # The closest pair uses the second target's only prediction.
        p = [(401, 400, 100), (398, 400, 100)]
        for truth in (g, g[::-1]):
            for detections in (p, p[::-1]):
                self.assertEqual(sorted(ev.match(truth, detections)), [2., 14.])
        # Either pairing is eligible, but total errors differ.
        p = [(409, 400, 100), (414, 400, 100)]
        self.assertEqual(sorted(ev.match(g, p)), [1., 9.])


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.labels = self.root/"private.json"
        self.archive = self.root/"private.zip"

    def test_directory_and_zip_identical_sparse_order_scaled_metrics(self):
        self.labels.write_text('{"2": [], "0": [[500,400,100],[800,450,120],[1000,500,60]]}')
        files = {"b/2.jpg": jpg(22), "a/2.jpg": b"unlabeled", "ignore.JPG": b"",
                 "a/10.jpg": jpg(11), "other.txt": b""}
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
                p = self.root/name
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(data)

        def detector(frame):
            self.assertEqual(frame.shape, (540, 960, 3))
            if frame[0, 0, 0] == 22:
                return [Detection(100, 100, 20, 40, .71)]
            self.assertEqual(frame[0, 0, 0], 11)
            return [Detection(251.5, 202, 35, 50, .70), Detection(404, 225, 40, 60, .9),
                    Detection(500, 250, 20, 30, .699), Detection(255, 200, 35, 50, .95)]

        with patch.object(ev, "detect", detector):
            scores = ev.evaluate(self.root, self.labels)
            self.assertEqual(scores, ev.evaluate(self.archive, self.labels))
        self.assertEqual(scores, [ev.FrameScore(0, (5., 8.), 1, 1), ev.FrameScore(2, (), 1, 0)])
        out = ev.report(scores)
        for s in ("#0 TP=2 FP=1 FN=1", "#2 TP=0 FP=1 FN=0", "TP=2 FP=2 FN=1",
                  "負例1枚　誤検出あり 1枚", "5px以内 1/2", "中央値 6.50px", "p95 7.85px"):
            self.assertIn(s, out)

    def test_cli_negative_only_undefined_metrics(self):
        self.labels.write_text('{"0":[]}')
        (self.root/"private.jpg").write_bytes(jpg())
        out = StringIO()
        with redirect_stdout(out):
            ev.main([str(self.root), "--labels", str(self.labels)])
        self.assertIn("TP=0 FP=0 FN=0", out.getvalue())
        self.assertIn("対象なし", out.getvalue())
        self.assertNotIn("private", out.getvalue())

    def test_bad_labels_are_not_counted_as_misses(self):
        for text in ('{', '{}', '[]', '{"0":[],"0":[]}', '{"01":[]}', '{"-1":[]}', '{"0":null}',
                     '{"0":[[500,500]]}', '{"0":[[200,200,60],[200,200,61]]}',
                     '{"0":[[200,200,true]]}', '{"0":[[NaN,200,70]]}', '{"0":[[200,200,1e500]]}',
                     '{"0":[[191,200,70]]}', '{"0":[[200,973,70]]}', '{"0":[[200,200,331]]}'):
            with self.subTest(text=text):
                self.labels.write_text(text)
                with self.assertRaises(ev.EvaluationError):
                    ev.read_labels(self.labels)
        self.labels.write_text('{"0":[[192,108,60],[1728,972,330]]}')
        self.assertEqual(len(ev.read_labels(self.labels)[0]), 2)

    def test_bad_input_never_emits_partial_metrics_or_paths(self):
        self.labels.write_text('{"0":[],"1":[]}')
        (self.root/"a.jpg").write_bytes(jpg())
        err, out = StringIO(), StringIO()
        with redirect_stderr(err), redirect_stdout(out), self.assertRaises(SystemExit):
            ev.main([str(self.root), "--labels", str(self.labels)])
        self.assertNotIn("private", err.getvalue())
        self.assertEqual(out.getvalue(), "")
        for data in (b"", b"broken", jpg(shape=(540, 720, 3))):
            (self.root/"b.jpg").write_bytes(data)
            with self.assertRaises(ev.EvaluationError):
                ev.evaluate(self.root, self.labels)
        with warnings.catch_warnings(), zipfile.ZipFile(self.archive, "w") as z:
            warnings.simplefilter("ignore", UserWarning)
            z.writestr("a.jpg", jpg())
            z.writestr("a.jpg", jpg())
        with self.assertRaisesRegex(ev.EvaluationError, "重複"):
            ev.evaluate(self.archive, self.labels)


if __name__ == "__main__":
    unittest.main()
