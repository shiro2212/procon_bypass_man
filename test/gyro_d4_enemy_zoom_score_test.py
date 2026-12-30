"""Synthetic previous report and fake detectors, without game data or weights."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_pair as pair
from enemy_track import Detection
import enemy_zoom_score as replay

SMALL = Detection((100, 110, 130, 184), .4)
LARGE = Detection((210, 100, 250, 175), .15)


class ZoomScoreTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "v32"
        self.previous = self.root / "v31"
        self.images = self.previous / "validation"
        self.model = self.previous / "training" / "candidate.onnx"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(b"model31")
        (self.model.parent / "result.json").write_text(json.dumps(dict(candidate=pair.digest(self.model))))
        self.folder = self.previous / "evaluation"
        base = self.root / "base.onnx"
        base.write_bytes(b"original")
        plan = dict(validation={a: a + ".mp4" for a in "CDE"}, reserved=[a + ".mp4" for a in "XYZ"],
                    weights={"640": pair.digest(base)})
        (self.root / "plan.json").write_text(json.dumps(plan))
        ledger = [dict(recording=a, role="validation" if a in "CDE" else "reserved",
                       alias=a, train=0, val=0) for a in "CDEXYZ"]
        windows, truth = [], []
        for alias in "CDE":
            (self.images / alias).mkdir(parents=True)
            for k in range(1, 5):
                window, start = alias + str(k), 1000*k
                windows.append(dict(window=window, recording=alias, first=start-25, start=start,
                                    end=start+900, stop=start+908))
                for i in range(start+30, start+900, 120):
                    (self.images / alias / f"{i:05d}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                    truth.append(dict(window=window, frame=i, status="enemy",
                                      x1=210, y1=100, x2=250, y2=175))
                    truth.append(dict(window=window, frame=i, status="enemy",
                                      x1=100, y1=110, x2=130, y2=184))
        for name, table in (("truth", truth), ("manifest", ledger), ("windows", windows)):
            pair.write(self.root / (name + ".csv"), table)
        self.image = np.zeros((1080, 1920, 3), np.uint8)
        self.before = Mock(side_effect=lambda _: [LARGE])
        with patch.object(pair.OnnxEnemy, "load", side_effect=[lambda _: [], self.before]), \
                patch.object(pair.cv, "imdecode", return_value=self.image):
            pair.evaluate(self.root, self.images, base, self.model, self.folder)
        self.before.reset_mock()
        self.info = self.folder / "provenance.json"
        self.metadata = json.loads(self.info.read_text())
        self.metadata["models"].update(v29="hash29", v30="hash30")
        self.info.write_text(json.dumps(self.metadata))

    def run_zoom(self, zoom):
        with patch.object(replay.OnnxEnemy, "load", return_value=self.before) as load, \
                patch.object(replay.cv, "imdecode", return_value=self.image):
            result = replay.evaluate(self.root, self.previous, self.out, zoom, settings={"crop": 320})
            load.assert_called_once_with(self.model, proposals=True)
            return result

    def test_full_image_called_once_boxes_are_independent_and_auditable(self):
        def zoom(image, rows):
            self.assertIs(image, self.image)
            self.assertEqual(rows, [LARGE])
            rows.extend((SMALL, SMALL))
            return rows, {"confirmed": 2}

        totals = self.run_zoom(zoom)
        self.assertEqual(self.before.call_count, 96)
        self.assertEqual(len(totals), 24)
        counts = [(r["model"], r["under75"], r["hits"], r["small_hits"], r["unmatched"])
                  for r in totals if r["alias"] == "all" and r["threshold"] == .15]
        self.assertEqual(counts, [("v31", 96, 96, 0, 0), ("candidate", 96, 192, 96, 96)])
        self.assertEqual(len(pair.read(self.out / "frames.csv")), 576)
        self.assertEqual(len(pair.read(self.out / "raw.csv")), 384)
        provenance = json.loads((self.out / "provenance.json").read_text())
        self.assertEqual(provenance["zoom"], {"crop": 320})
        self.assertEqual(provenance["models"], dict.fromkeys(("v31", "candidate"), pair.digest(self.model)))
        audit = json.loads((self.out / "audit.json").read_text())
        self.assertEqual(len(audit), 96)
        self.assertEqual(audit[0], dict(window="C1", frame=1030, alias="C", image="C/01030.png",
                                        audit={"confirmed": 2}))
        self.assertEqual({r["image"] for r in audit}, set(self.metadata["images"]))

    def test_hashes_protocol_checked_before_detector_load(self):
        with patch.object(replay.OnnxEnemy, "load") as load:
            for edits in [dict(images={}), dict(inputs={}), dict(iou=.1), dict(thresholds=[.15]),
                          dict(models=dict(self.metadata["models"], candidate="different"))]:
                self.info.write_text(json.dumps(dict(self.metadata, **edits)))
                with self.subTest(edits=edits), self.assertRaises(ValueError):
                    replay.evaluate(self.root, self.previous, self.out, Mock())
            self.info.write_text(json.dumps(self.metadata))
            (self.images / "E" / "04870.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "images"):
                replay.evaluate(self.root, self.previous, self.out, Mock())
            load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_changed_pixels_after_preflight_are_rejected(self):
        def zoom(image, detections):
            (self.images / "C" / "01150.png").write_bytes(b"\x89PNG\r\n\x1a\nchanged")
            return detections, {}

        with self.assertRaisesRegex(ValueError, "PNG"):
            self.run_zoom(zoom)
        self.assertEqual(self.before.call_count, 1)
        self.assertFalse(self.out.exists())

    def test_reject_changed_score_in_each_prior_table(self):
        for name in ("frames", "totals"):
            path = self.folder / (name + ".csv")
            data = path.read_bytes()
            table = pair.read(path)
            self.assertEqual(table[-1]["model"], "candidate")
            table[-1]["hits"] = "0"
            path.unlink()
            pair.write(path, table)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.run_zoom(lambda image, rows: (rows, {}))
            self.assertFalse(self.out.exists())
            path.write_bytes(data)

    def test_reject_partial_report_on_invalid_evidence(self):
        with self.assertRaises(ValueError):
            self.run_zoom(lambda image, rows: (rows, {"score": float("nan")}))
        self.assertFalse(self.out.exists())

    def test_missing_or_duplicate_prior_row_and_existing_output(self):
        rows = pair.read(self.folder / "frames.csv")
        rows = [dict(r, model="v31") for r in rows if r["model"] == "candidate"]
        for bad in [rows[1:], rows + [rows[0]]]:
            with self.assertRaisesRegex(ValueError, "frames"):
                replay.verify_v31(self.previous, bad, [])
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "new output"):
            self.run_zoom(Mock())


if __name__ == "__main__":
    unittest.main()
