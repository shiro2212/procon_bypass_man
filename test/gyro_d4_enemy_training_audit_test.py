"""Synthetic checks only. No dataset, model, recording or console needed."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_training_audit as audit


class TrainingAuditTest(unittest.TestCase):
    def test_strict_allowlist(self):
        rec = "20000101-010101"
        name = rec + "_000001.jpg"
        self.assertEqual(audit.recording(name, {rec}, base=False), rec)
        self.assertEqual(audit.recording("job3_"+name, {rec}, base=True), rec)
        for file in ("../"+name, "job3_"+name, "20000101-010102_000001.jpg", name+".zip"):
            with self.assertRaises(ValueError):
                audit.recording(file, {rec}, base=False)

    def test_changed_inventory_rejected_before_reading_images(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fake.csv"
            path.write_text("recording,role\nother,yolo\n")
            with self.assertRaisesRegex(ValueError, "Changed"):
                audit.sources(path)

    def test_labels(self):
        self.assertEqual(audit.yolo_boxes(""), [])
        self.assertEqual(audit.yolo_boxes("0 .5 .5 .25 .5\n"), [(720., 270., 1200., 810.)])
        for line in ("1 .5 .5 .25 .5", "0 nan 0 0 0", "0 .5 .9 .1 .5", "0 .5 .5 0 .1",
                     "0 .5 .5 .1 .1\n0 .5 .5 .1 .1"):
            with self.assertRaises(ValueError):
                audit.yolo_boxes(line)

    def test_height_uses_unrounded_boxes(self):
        box, = audit.yolo_boxes("0 .5 .5 .02 .069161")
        self.assertEqual(audit.describe(box)["size"], "28-74")
        self.assertEqual([audit.band(v) for v in (27.99, 28, 74.99, 75)],
                         ["<28", "28-74", "28-74", "75+"])

    def test_hues(self):
        self.assertEqual([audit.hue_group(v) for v in (None, 15, 45, 46, 110, 155, 156)],
                         ["unknown", "yellow", "yellow", "other", "purple", "purple", "other"])

    def test_hud_complement_and_missing(self):
        good = dict(hud="purple", own_h=27, enemy_h=126)
        absent = dict(hud="unknown", own_h=None, enemy_h=None)
        reverse = dict(hud="yellow", own_h=126, enemy_h=27)
        pair = audit.consensus([good]*9+[reverse, absent])
        self.assertEqual((pair["ink"], pair["agreeing"], pair["readable"]), ("purple", 9, 10))
        for invalid in ([absent]*8, [good]*3+[absent]*5, [good]*4+[reverse]*2,
                        [dict(good, own_h=126)]*5):
            with self.assertRaises(ValueError):
                audit.consensus(invalid)

    def test_observe_sharp_thresholds_and_missing_hud(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.png"
            a = np.zeros((1080, 1920, 3), np.uint8)
            a[256:276, 100:120, 0] = [74, 75, 175, 176]*5
            cv.imwrite(str(path), a)
            digest = sha256(path.read_bytes()).hexdigest()
            frame, (box,) = audit.observe(("s", path, [[100, 256, 120, 276]], "small", None, digest))
            self.assertEqual(frame["hud"], "unknown")
            self.assertIsNone(box["enemy"])
            self.assertEqual((box["bright"], box["dark"]), (.25, .25))
            with self.assertRaises(ValueError):
                audit.observe(("s", path, [], "negative", None, "invalid"))

    def test_multiple_boxes_and_pool_exclusion(self):
        rec = dict(recording="r", hud="yellow", own_h=125, enemy_h=27, split="base", source="base")
        items = [(dict(rec, filename=str(i)), [dict(target=1), dict(target=2)] if i == 0 else [])
                 for i in range(3)]
        pool = [(dict(rec, filename=str(i), split="pool", source="pool"), []) for i in range(3)]
        frames, boxes, videos = audit.training(items + pool)
        self.assertEqual((len(frames), len(boxes), len(videos)), (6, 2, 2))
        self.assertEqual(videos[0]["positive_frames"], 1)
        self.assertIsNone(videos[1]["boxes"])

    def test_empty_group_is_not_a_zero_measurement(self):
        s = audit.measurements([])
        self.assertIsNone(s["median_bright"])
        self.assertIsNone(s["raw15"])
        self.assertEqual(s["measured"], 0)

    def test_summary_missing_reference_and_threshold_equality(self):
        row = dict(split="v35", recording="r", filename="f", size="28-74", height=50, ink="purple",
                   hud="purple", raw15=True, result="d4", dark=0., bright=.2, enemy=.25)
        rows = [row, dict(row, bright=None, raw15=False, result="weak", hud="unknown")]
        s = audit.measurements(rows)
        self.assertEqual((s["boxes"], s["measured"], s["frames"], s["hud_agrees"]), (2, 1, 1, 1))
        self.assertEqual((s["bright_below_20"], s["bright_below_25"]), (0, 1))
        self.assertEqual((s["raw15"], s["detected"]), (1, 0))
        self.assertEqual(len(list(audit.summarize(rows))), 36)


    def test_coverage_and_equality(self):
        row = dict(split="base", source="base", recording="r1", filename="f", size="28-74",
                   height=51, ink="purple", hud="purple", raw15=None, result=None, dark=0.,
                   bright=.2, enemy=.25)
        purple = dict(row, split="v35", source="H", recording="r2", raw15=False, result="weak")
        rows = [row, dict(row, ink="yellow", recording="r3"), purple, dict(purple, height=49)]
        self.assertEqual(len(list(audit.by_recording(rows))), 18)
        h = {r["selection"]: r for r in audit.coverage(rows) if r["subset"] == "H"}
        self.assertEqual(h["below_base_min"]["boxes"], 1)
        self.assertEqual(h["50-74"]["boxes"], 1)
        self.assertEqual(h["28-74_bright<20%"]["boxes"], 0)
        self.assertEqual(h["28-74_bright>=20%"]["boxes"], 2)


if __name__ == "__main__":
    unittest.main()
