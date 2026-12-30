"""Paired detector scoring with synthetic metadata, image stubs and detections."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_pair as pair
from enemy_track import Detection

SMALL = (100, 100, 120, 174)
LARGE = (200, 100, 220, 175)


class PairTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "images"
        self.out = self.root / "report"
        self.baseline, self.candidate = self.root / "old.onnx", self.root / "new.onnx"
        self.baseline.write_bytes(b"baseline")
        self.candidate.write_bytes(b"candidate")
        self.plan = dict(validation={a: a + ".mp4" for a in "CDE"},
                         reserved=[a + ".mp4" for a in "XYZ"],
                         weights={"640": pair.digest(self.baseline)})
        self.ledger = [dict(recording=a, role="validation" if a in "CDE" else "reserved",
                            alias=a, train=0, val=0) for a in "CDEXYZ"]
        self.windows, self.truth = [], []
        for a in "CDE":
            (self.images / a).mkdir(parents=True)
            for k in range(1, 5):
                w, start = f"{a}{k}", 1000*k
                self.windows.append(dict(window=w, recording=a, first=start-25, start=start,
                                         end=start+900, stop=start+908))
                for i in range(start+30, start+900, 120):
                    (self.images / a / f"{i:05d}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                    self.truth.append(dict(window=w, frame=i, status="enemy" if i == start+30 else "empty",
                                           x1=100, y1=100, x2=120, y2=174))
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        pair.write(self.root / "manifest.csv", self.ledger)
        pair.write(self.root / "windows.csv", self.windows)
        pair.write(self.root / "truth.csv", self.truth)

    def evaluate(self):
        return pair.evaluate(self.root, self.images, self.baseline, self.candidate, self.out)

    def test_paired_data_and_denominators(self):
        def before(_):
            return [Detection(SMALL, .15)]

        def after(_):
            return [Detection(SMALL, .05), Detection(LARGE, .025)]

        with patch.object(pair.OnnxEnemy, "load", side_effect=[before, after]) as load, \
                patch.object(pair.cv, "imdecode", return_value=np.zeros((1080, 1920, 3), np.uint8)) as decode:
            totals = self.evaluate()
        self.assertEqual(decode.call_count, 96)
        self.assertTrue(all(c.kwargs == {"proposals": True} for c in load.call_args_list))
        self.assertEqual(len(totals), 24)
        report = {(r["model"], r["threshold"], r["alias"]): r for r in totals}
        old = report["baseline", .15, "all"]
        self.assertEqual((old["frames"], old["hits"], old["small_hits"], old["unmatched"]),
                         (96, 12, 12, 84))
        self.assertEqual((old["empty_fp"], old["precision"]), (84, .125))
        self.assertEqual(report["candidate", .15, "all"]["precision"], "")
        self.assertEqual(report["candidate", .05, "C"]["recall"], 1)
        self.assertEqual(report["candidate", .025, "C"]["unmatched"], 60)
        self.assertEqual(len(pair.read(self.out / "raw.csv")), 288)
        self.assertEqual(len(pair.read(self.out / "frames.csv")), 576)
        self.assertEqual(len(pair.read(self.out / "unmatched.csv")), 516)
        with self.assertRaisesRegex(ValueError, "new output"):
            self.evaluate()

    def prepare_previous(self):
        self.previous = self.root / "v29"
        self.old = self.previous / "training" / "candidate.onnx"
        self.old.parent.mkdir(parents=True)
        self.old.write_bytes(b"v29")
        self.detectors = [lambda _: [Detection(SMALL, .15)],
                          lambda _: [Detection(LARGE, .05)], lambda _: []]
        self.image = np.zeros((1080, 1920, 3), np.uint8)
        with patch.object(pair.OnnxEnemy, "load", side_effect=self.detectors[:2]), \
                patch.object(pair.cv, "imdecode", return_value=self.image):
            pair.evaluate(self.root, self.images, self.baseline, self.old, self.previous / "evaluation")

    def three_models(self):
        return pair.evaluate(self.root, self.images, self.baseline, self.candidate, self.out,
                             previous=self.previous)

    def test_three_models_replay_both_previous_detectors_on_the_same_images(self):
        self.prepare_previous()
        with patch.object(pair.OnnxEnemy, "load", side_effect=self.detectors) as load, \
                patch.object(pair.cv, "imdecode", return_value=self.image) as decode:
            totals = self.three_models()
        self.assertEqual([c.args[0] for c in load.call_args_list], [self.baseline, self.old, self.candidate])
        self.assertEqual(decode.call_count, 96)
        self.assertEqual(len(totals), 36)
        self.assertEqual(len(pair.read(self.out / "frames.csv")), 864)
        all05 = {r["model"]: r["boxes"] for r in totals if r["threshold"] == .05 and r["alias"] == "all"}
        self.assertEqual(all05, {"baseline": 96, "v29": 96, "candidate": 0})
        provenance = json.loads((self.out / "provenance.json").read_text())
        self.assertEqual(provenance["models"]["v29"], pair.digest(self.old))

    def prepare_v30(self):
        self.prepare_previous()
        self.v30 = self.root / "v30"
        self.third = self.v30 / "training" / "candidate.onnx"
        self.third.parent.mkdir(parents=True)
        self.third.write_bytes(b"v30")
        with patch.object(pair.OnnxEnemy, "load", side_effect=self.detectors), \
                patch.object(pair.cv, "imdecode", return_value=self.image):
            pair.evaluate(self.root, self.images, self.baseline, self.third,
                          self.v30 / "evaluation", previous=self.previous)
        self.detectors.append(lambda _: [Detection(SMALL, .2), Detection(LARGE, .15)])

    def four_models(self):
        return pair.evaluate(self.root, self.images, self.baseline, self.candidate, self.out,
                             previous=self.previous, v30=self.v30)

    def test_four_models_replay_and_report_in_order(self):
        self.prepare_v30()
        with patch.object(pair.OnnxEnemy, "load", side_effect=self.detectors) as load, \
                patch.object(pair.cv, "imdecode", return_value=self.image) as decode:
            totals = self.four_models()
        paths = [self.baseline, self.old, self.third, self.candidate]
        self.assertEqual([c.args[0] for c in load.call_args_list], paths)
        self.assertEqual(decode.call_count, 96)
        self.assertEqual(len(totals), 48)
        self.assertEqual(len(pair.read(self.out / "frames.csv")), 1152)
        summary = [(r["model"], r["hits"], r["unmatched"]) for r in totals
                   if r["threshold"] == .15 and r["alias"] == "all"]
        self.assertEqual(summary, [("baseline", 12, 84), ("v29", 0, 0),
                                   ("v30", 0, 0), ("candidate", 12, 180)])
        provenance = json.loads((self.out / "provenance.json").read_text())
        self.assertEqual(provenance["models"]["v30"], pair.digest(self.third))

    def test_v30_requires_v29_and_verified_weights_before_inference(self):
        self.prepare_v30()
        with patch.object(pair.OnnxEnemy, "load") as load:
            with self.assertRaisesRegex(ValueError, "requires --previous"):
                pair.evaluate(self.root, self.images, self.baseline, self.candidate, self.out,
                              v30=self.v30)
            self.third.write_bytes(b"different v30")
            with self.assertRaisesRegex(ValueError, "Previous model mismatch"):
                self.four_models()
            load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_reject_drift_in_v30_frame_or_aggregate_before_publishing(self):
        self.prepare_v30()
        for table in ("frames", "totals"):
            path = self.v30 / "evaluation" / (table + ".csv")
            original = path.read_bytes()
            rows = pair.read(path)
            row = next(r for r in rows if r["model"] == "candidate" and r["threshold"] == "0.025")
            row["unmatched"] = "1"
            path.unlink()
            pair.write(path, rows)
            with self.subTest(table=table), \
                    patch.object(pair.OnnxEnemy, "load", side_effect=self.detectors), \
                    patch.object(pair.cv, "imdecode", return_value=self.image), \
                    self.assertRaisesRegex(ValueError, table + " results not reproduced"):
                self.four_models()
            self.assertFalse(self.out.exists())
            path.write_bytes(original)

    def test_previous_hashes_and_protocol_checked_before_inference(self):
        self.prepare_previous()
        info = self.previous / "evaluation" / "provenance.json"
        original = json.loads(info.read_text())
        with patch.object(pair.OnnxEnemy, "load") as load:
            for key, value in [("models", {}), ("inputs", {}), ("images", {}), ("iou", .4),
                               ("thresholds", [.15, .05])]:
                info.write_text(json.dumps({**original, key: value}))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Previous"):
                    self.three_models()
            info.write_text(json.dumps(original))
            self.candidate.write_bytes(self.old.read_bytes())
            with self.assertRaisesRegex(ValueError, "Identical model"):
                self.three_models()
            load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_reject_per_frame_drift_even_with_unchanged_totals(self):
        self.prepare_previous()
        path = self.previous / "evaluation" / "frames.csv"
        original = pair.read(path)
        for model, cutoff in [("baseline", "0.15"), ("candidate", "0.025")]:
            rows = [dict(r) for r in original]
            subset = [r for r in rows if r["model"] == model and r["threshold"] == cutoff]
            for key in pair.COUNTS:
                subset[0][key], subset[1][key] = subset[1][key], subset[0][key]
            path.unlink()
            pair.write(path, rows)
            with patch.object(pair.OnnxEnemy, "load", side_effect=self.detectors), \
                    patch.object(pair.cv, "imdecode", return_value=self.image), \
                    self.assertRaisesRegex(ValueError, "not reproduced"):
                self.three_models()
            self.assertFalse(self.out.exists())

    def test_reject_incorrect_validation_alias_or_reserved_source(self):
        for edit in (dict(validation=dict(C="C.mp4", D="D.mp4", E="X.mp4")),
                     dict(reserved=["C.mp4", "X.mp4", "Y.mp4"])):
            with self.assertRaisesRegex(ValueError, "split"):
                pair.schedule(self.root, self.images, dict(self.plan, **edit))
        self.windows[0]["recording"] = "X"
        (self.root / "windows.csv").unlink()
        pair.write(self.root / "windows.csv", self.windows)
        with self.assertRaisesRegex(ValueError, "held out"):
            self.evaluate()

    def test_incomplete_or_linked_images_rejected_before_inference(self):
        file = self.images / "E" / "04870.png"
        file.unlink()
        with self.assertRaisesRegex(ValueError, "images"):
            self.evaluate()
        file.symlink_to(self.images / "C" / "04870.png")
        with self.assertRaisesRegex(ValueError, "regular image"):
            self.evaluate()
        self.assertFalse(self.out.exists())

    def test_reject_drifted_frames_and_models(self):
        self.baseline.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "baseline"):
            self.evaluate()
        self.truth[-1]["frame"] += 1
        (self.root / "truth.csv").unlink()
        pair.write(self.root / "truth.csv", self.truth)
        with self.assertRaisesRegex(ValueError, "off-schedule"):
            self.evaluate()

    def test_padding_proposal_counts_as_unmatched(self):
        rows = list(pair.proposals({}, [Detection((10, 0, 30, -74), .2)], [SMALL], []))
        counts, misses = pair.score([SMALL], [], rows, .15)
        self.assertEqual(counts["unmatched"], 1)
        self.assertEqual((misses[0]["y2"], misses[0]["best_iou"]), (-74, 0))

    def test_duplicates_unclear_and_small_boundary(self):
        truth, unclear = [LARGE], [SMALL]
        detections = [Detection(b, .4) for b in (LARGE, LARGE, SMALL, (119, 100, 150, 174))]
        rows = list(pair.proposals({}, detections, truth, unclear))
        counts, misses = pair.score(truth, unclear, rows, .15)
        self.assertEqual([counts[k] for k in pair.COUNTS], [1, 0, 1, 0, 4, 3, 1, 2, 0])
        self.assertEqual(sorted(r["best_iou"] for r in misses), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
