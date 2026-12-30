"""Offline purple survey tests. Fixtures only, no recording or model required."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_purple_sources as survey
import enemy_purple_track as track
import enemy_purple_material as report


def box(**kwargs):
    return dict(dict(box=[400, 400, 424, 449], confidence=.10, marker=False, device=False,
                     enemy=.12, own=.11, height=49), **kwargs)


class PurpleSurveyTest(unittest.TestCase):
    def test_exclude_recordings_and_sealed_days_before_probe(self):
        records = [dict(recording=f"2025010{i}-000000", role=role, bytes=str(i))
                   for i, role in enumerate(("previous", "validation", "reserved", "mining"), 1)]
        with TemporaryDirectory() as d:
            root = Path(d)
            for r in records:
                (root / (r["recording"] + ".mp4")).write_bytes(b"test")
            for i, day in enumerate((1, 2, 3, 4, 5), 11):
                (root / f"2025010{day}-010101.mp4").write_bytes(b"x"*i)
            (root / "20250201-020202.mp4").write_bytes(b"abc")  # copy of sealed byte length
            (root / "20250104-020202_export.mp4").write_bytes(b"abcd")
            (root / "frame/20250105-010101").mkdir(parents=True)
            (root / "20250202-000000.mp4").symlink_to(root / "20250101-010101.mp4")
            with patch.object(survey.subprocess, "check_output", side_effect=AssertionError):
                found, reasons = survey.discover(records, [root])
            self.assertEqual([r[1] for r in found.values()], ["same_day", "same_day", "separate"])
            self.assertEqual(reasons["sealed_day"], 1)
            self.assertEqual(reasons["assigned_or_legacy"], 5)
            self.assertEqual(reasons["possible_copy"], 1)
            self.assertEqual(reasons["link_or_invalid"], 1)
            self.assertEqual(reasons["non_original"], 1)

    def test_bad_manifest_never_lists_sources(self):
        with TemporaryDirectory() as d:
            m = Path(d) / "manifest.csv"
            m.write_text("recording,role\n")
            with patch.object(survey, "discover", side_effect=AssertionError):
                with self.assertRaises(ValueError):
                    survey.inventory(m, [])

    def test_hud_consensus(self):
        stream = json.dumps(dict(streams=[dict(width=1920, height=1080, duration=42)]))
        with patch.object(survey, "source", return_value=[]), \
                patch.object(survey.subprocess, "check_output", return_value=stream):
            for pairs, ink in (([(27, 126)]*4 + [None]*3, "purple"),
                               ([(27, 126)]*3 + [None]*4, "unknown"),
                               ([(126, 27)]*7, "yellow"),
                               ([(126, 27)]*5 + [(27, 126)]*2, "unknown")):
                with patch.object(survey, "capture", side_effect=pairs):
                    row, frames = survey.screen((Path("test.mp4"), "separate", 123))
                self.assertEqual(row["ink"], ink)
                self.assertEqual(len(frames), 7)
                self.assertEqual([f["seconds"] for f in frames], list(range(3, 42, 6)))

    def test_failed_probe_is_not_a_negative(self):
        with patch.object(survey, "source", return_value=[]), \
                patch.object(survey.subprocess, "check_output", return_value="{}"):
            row, frames = survey.screen((Path("test.mp4"), "separate", 123))
        self.assertEqual((row["status"], row["ink"], frames), ("unreadable", "unknown", []))

    def test_wrong_recording_rejected_before_scan(self):
        with patch.object(track, "inventory", return_value=({}, {})):
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                track.run(None, [], ["bad"], None, None, None, None)

    def test_seed_needs_one_unambiguous_candidate(self):
        self.assertEqual(track.seed(dict(boxes=[box()])), box())
        self.assertIsNone(track.seed(dict(boxes=[box(), box()])))
        for invalid in (box(device=True), box(marker=True), box(own=.12), box(confidence=.0999),
                        box(height=100), box(height=23.9), box(enemy=.119)):
            self.assertIsNone(track.seed(dict(boxes=[invalid])))
            self.assertEqual(track.seed(dict(boxes=[invalid, box()])), box())

    def test_width_is_checked_after_unique_choice(self):
        narrow = box(box=[100, 100, 115, 149])
        self.assertIsNone(track.seed(dict(boxes=[narrow])))
        self.assertIsNone(track.seed(dict(boxes=[narrow, box()])))

    def test_anchor_identity_and_ink(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            frame = dict(frame=24, filename="test_000024.jpg", colors=[126, 27], boxes=[box()], pts=.4)
            report_data = dict(recording="test", step=24, sampled=3, bytes=123, frames=[frame])
            record = folder / "candidates.json"
            record.write_text(json.dumps(report_data))
            self.assertFalse(track.anchors(folder, "test", 123)[1])
            with self.assertRaisesRegex(ValueError, "Wrong scan"):
                track.anchors(folder, "test", 124)
            frame.update(colors=[27, 126], filename="../other.jpg")
            record.write_text(json.dumps(report_data))
            with self.assertRaisesRegex(ValueError, "Invalid frame"):
                track.anchors(folder, "test", 123)

    def test_match_list_requires_purple_full_hd(self):
        match = dict(ink="purple", width="1920", height="1080")
        items = dict(ok=match, unreadable=dict(ink="unknown", width="", height=""),
                     small=dict(match, width="1280", height="720"), wrong=dict(match, ink="yellow"))
        self.assertEqual(report.matches(items), ["ok"])

    def test_inside_and_background_are_disjoint(self):
        image = np.zeros((12, 12, 3), np.uint8)
        image[:4, :4, 0] = 176
        image[:4, :2, 0] = 175
        with patch.object(report, "_teams", return_value=None):
            values = report.light(image, [0, 0, 4, 4])
        self.assertEqual((values["bright"], values["background"]), (.5, 0))
        self.assertIsNone(values["background_purple"])

    def test_roles_size_and_candidate_types_stay_separate(self):
        one = dict(role="same_day", recording="ABC", kind="anchor", bright=.20,
                   background=.5, height=49.999, anchor="A")
        rows = [one, dict(one, height=50), dict(one, kind="confirmed"), dict(one, role="separate")]
        result = list(report.outline(rows, "same_day", "all"))
        self.assertEqual([r["count"] for r in result], [2, 1, 1, 1, 1, 0])
        self.assertEqual((result[0]["medium"], result[0]["bg_high"], result[0]["origins"]), (2, 2, 1))
        self.assertIsNone(result[-1]["median_bright"])

    def test_quota_is_reported_separately_from_pool_size(self):
        row = dict(role="same_day", recording="ABC", kind="confirmed", bright=.20,
                   background=.5, height=45, anchor="A")
        values = report.distribution([dict(row, within_cap=i < 30) for i in range(31)])
        self.assertEqual((values["count"], values["within_cap"]), (31, 30))


if __name__ == "__main__":
    unittest.main()
