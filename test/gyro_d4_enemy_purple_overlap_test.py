"""Synthetic data only. Do not open recordings or fixed validation images."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_purple_overlap as images
import enemy_purple_risk as risk


class OverlapTest(unittest.TestCase):
    def test_reject_changed_manifest_before_any_images(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "extension").mkdir()
            (root / "extension/manifest.csv").write_text("modified")
            with self.assertRaisesRegex(ValueError, "Changed manifest.csv"):
                images.inputs(root, root, root)

    def test_v31_crop_and_strict_boundary(self):
        source = np.zeros((1080, 1920, 3), np.uint8)
        a = dict(thumb=images.patch(source))
        source[:] = 120
        source[135:922, 64:1856] = 9
        b = dict(thumb=images.patch(source))
        self.assertEqual(b["thumb"].shape, (24, 48, 3))
        self.assertEqual(images.mae(a, b), 9)
        rows = [dict(score=x, same_pixels=x == 0) for x in (0, 8.9999, 9)]
        stats = risk.duplicates("fixture", rows)
        self.assertEqual((stats["pixel_equal"], stats["mae_below9"]), (1, 2))

    def test_mask_gauge_reticle_player_and_expanded_target(self):
        mask = images.area_mask([[200, 400, 240, 440]])
        for x, y in ((600, 20), (890, 98), (480, 270), (400, 350), (110, 210),
                     (84, 184), (120, 230), (50, 410)):
            self.assertEqual(mask[y, x], 0)
        self.assertEqual(mask[200, 80], 255)

    def test_geometry_blank_and_repeating(self):
        blank = dict(desc=np.zeros((0, 128), np.float32))
        repeated = dict(desc=np.ones((12, 128), np.float32))
        for x in (blank, repeated):
            self.assertEqual(images.geometry(x, x), (0, 0, []))

    def test_geometry_recovers_movement_and_rejects_outlier(self):
        p = np.float32([[50, 100], [290, 112], [500, 106], [300, 242], [60, 215], [370, 360]])
        q = p + np.float32([15, 30])
        q[-1] = (785, 89)
        desc = np.eye(len(p), 128, dtype=np.float32)
        n, spread, links = images.geometry(dict(points=p, desc=desc), dict(points=q, desc=desc))
        self.assertEqual((n, spread), (5, 5))
        for x, y, u, v in links:
            self.assertAlmostEqual(u-x, 10)
            self.assertAlmostEqual(v-y, 20)

    def test_sift_over_shifted_texture(self):
        rng = np.random.default_rng(26)
        texture = rng.integers(0, 256, (540, 960), np.uint8)

        def features(gray):
            bgr = cv.cvtColor(cv.resize(gray, (1920, 1080)), cv.COLOR_GRAY2BGR)
            pts, desc, _, _ = images.describe(bgr, [])
            return dict(points=pts, desc=desc)

        n, spread, _ = images.geometry(features(texture), features(np.roll(texture, 16, 1)))
        self.assertGreater(n, 40)
        self.assertGreater(spread, 2)

    def test_strongest_key_and_multiple_cells(self):
        rows = [dict(candidate=k, frame=i, inliers=n, spread=d, height=h, score=e, background_gap=.5)
                for i, (k, n, d, e, h) in enumerate([
                    ("a", 6, 1, 10, 49), ("a", 6, 2, 24, 49), ("a", 5, 2, 26, 49),
                    ("b", 4, 2, 20, 50), ("c", 0, 0, 28, 46)])]
        self.assertEqual(min(rows, key=images.strongest)["frame"], 1)
        s = risk.similarity("fixture", rows)
        self.assertEqual((s["multiple_cells"], s["multiple_candidates"], s["multiple_below50"]), (3, 2, 1))

    def test_interval_chaining_with_recording_boundary(self):
        rows = [dict(recording=k, pts=t) for k, t in [("a", 1), ("a", 0), ("a", .5), ("b", 0), ("b", 1)]]
        self.assertEqual(risk.intervals(rows, .5), 3)
        self.assertEqual(risk.intervals(rows, 1.), 2)
        self.assertEqual(risk.intervals([], .5), 0)

    def test_same_date_differs_from_same_stage(self):
        refs = [dict(recording="20240101-100000", alias="H", stage="shipyard")]

        def record(rec, stage):
            return dict(recording=rec, stage=stage, height=50, bright_box=.2, pts=0, anchor=rec, within_cap=True)

        rows = [record("20240101-090000", "park"), record("20240102-090000", "shipyard")]
        s = {r["group"]: r for r in risk.inventory_groups(rows, refs)}
        self.assertEqual(s["separate_day"]["images"], 1)
        self.assertEqual(s["other_than_HI"]["images"], 1)
        self.assertEqual((s["all"]["dark_boxes"], s["all"]["below50"]), (0, 0))

    def test_day_independence_ignores_unused_pool(self):
        refs = [dict(alias=k, recording="2025010%d-100000" % i) for i, k in enumerate("CDEH", 1)]
        candidates = [dict(recording="20250104-110000")]
        training = [dict(recording="2025010%d-111000" % i, split=s)
                    for i, s in enumerate(["pool", "base", "v31"], 1)]
        groups = risk.day_groups(refs, candidates, training)
        self.assertEqual(groups["exclude_candidate_days"], "CDE")
        self.assertEqual(groups["exclude_training_days"], "CH")
        self.assertEqual(groups["exclude_both"], "C")

    def test_survey_counts_missing_readings_and_rejects_validation_date(self):
        row = dict(recording="20240101-020304", role="separate", duration="60", status="insufficient",
                   sampled="7", readable="0", ink="unknown")
        retry = dict(recording=row["recording"], frames="12", readable="0", ink="unknown")
        days = list(risk.other_days([row], [retry], [], []))
        self.assertEqual((days[0]["keyframes"], days[0]["purple_confirmed"], days[0]["from_60s"]), (12, 0, 1))
        with self.assertRaisesRegex(ValueError, "Overlap"):
            list(risk.other_days([row], [retry], [dict(recording="20240101-000001")], []))

    def test_purple_floor_is_strict_and_excludes_yellow(self):
        targets = [dict(alias=a, height=h, ink=c) for a, h, c in [
            ("C", 22, "yellow"), ("H", 39, "purple"), ("H", 39.5, "purple"), ("H", 50, "purple")]]
        frames = [dict(window="C1", truth=1, hits=1, unmatched=1),
                  dict(window="H1", truth=3, hits=0, unmatched=0)]
        result = risk.evaluation("sample", "CH", targets, frames, 39.5)
        self.assertEqual((result["below50"], result["purple_below50"],
                          result["purple_small_below_candidate_min"]), (3, 2, 1))
        self.assertEqual(risk.evaluation("empty", "", targets, frames, 39.5)["frames"], 0)


if __name__ == "__main__":
    unittest.main()
