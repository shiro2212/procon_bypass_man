"""Synthetic fixtures for the v39 archive review. Never open a real recording."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_purple_lobby as scan
import enemy_purple_lobby_review as review


def mock_frame(i, menu=True, both=False):
    return dict(frame=i, lobby=.97 if menu else 0., custom=.96, menu=menu,
                both_teams=both, own_h=29 if both else None, enemy_h=128 if both else None)


class LobbyTest(unittest.TestCase):
    def setUp(self):
        name = "20231212-120000"
        self.row = dict(recording=name, status="insufficient", role="separate", bytes="83",
                        ink="unknown", sampled="7", readable="0", height="1080", width="1920", duration="1")
        self.retry = dict(recording=name, ink="unknown", readable="0", exit_code="0", frames="2")
        self.found = {name: (Path(name + ".mp4"), "separate", 83)}
        self.canvas = np.zeros((110, 1920, 3), np.uint8)
        self.image = np.zeros((1080, 1920, 3), np.uint8)
        self.image[914:1068, 1680:1852] = np.random.default_rng(39).integers(
            0, 256, (154, 172, 3), np.uint8)
        self.ref = scan.labels(scan.regions(self.image))

    def test_only_separate_unresolved(self):
        name = self.row["recording"]
        self.assertEqual(scan.unresolved([self.row], [self.retry], self.found),
                         {name: (Path(name + ".mp4"), self.row)})
        for role in ("same_day", "previous", "reserved", "validation", "mining"):
            self.assertEqual(scan.unresolved([dict(self.row, role=role)], [], {}), {})
        for status in ("ok", "unreadable"):
            self.assertEqual(scan.unresolved([dict(self.row, status=status)], [], {}), {})

    def test_changed_source_or_failed_second_pass(self):
        for role, size in (("same_day", 83), ("separate", 99)):
            name = self.row["recording"]
            with self.assertRaisesRegex(ValueError, "Reassigned"):
                scan.unresolved([self.row], [self.retry], {name: (Path(name+".mp4"), role, size)})
        for key in ("exit_code", "readable"):
            with self.assertRaisesRegex(ValueError, "unresolved"):
                scan.unresolved([self.row], [dict(self.retry, **{key: "1"})], self.found)

    def test_fail_before_video_on_changed_table(self):
        with TemporaryDirectory() as folder, patch.object(scan, "capture", side_effect=AssertionError):
            path = Path(folder)
            (path / "survey").mkdir()
            (path / "survey/recordings.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                scan.run(path / "manifest", [], path, path / "out")
            self.assertFalse((path / "out").exists())

    def test_regions_match_fixed_hud_and_two_menu_rows(self):
        self.image[28:109, 570:860] = (0, 255, 255)
        self.image[28:109, 1050:1350] = (255, 0, 55)
        parts = scan.regions(self.image)
        self.assertEqual(parts.shape, scan.SHAPE)
        row = scan.inspect(parts, self.ref, self.canvas)
        self.assertTrue(row["menu"])
        self.assertTrue(review.is_yellow_purple(row))
        self.assertEqual(scan._teams(self.image), (row["own_h"], row["enemy_h"]))
        self.assertFalse(scan.inspect(scan.regions(np.zeros_like(self.image)), self.ref, self.canvas)["both_teams"])

    def test_either_label_missing(self):
        for x, y in ((1728, 932), (1684, 1004)):
            image = self.image.copy()
            image[y:y+48, x:x+120] = 0
            self.assertFalse(scan.inspect(scan.regions(image), self.ref, self.canvas)["menu"])

    def test_menu_cutoff_inclusive(self):
        parts = scan.regions(self.image)
        for score, expected in ((.80, True), (.799, False)):
            with patch.object(scan.cv, "matchTemplate", return_value=np.array([[score]])):
                self.assertEqual(scan.inspect(parts, self.ref, self.canvas)["menu"], expected)

    def test_separate_burst_and_gap_counts(self):
        frames = [mock_frame(0), mock_frame(1, both=True), mock_frame(2, False, True), mock_frame(3, False)]
        counts = scan.summary(self.row, frames, len(frames))
        self.assertEqual((counts["menu"], counts["no_menu"], counts["both_teams"],
                          counts["teams_without_menu"]), (2, 2, 2, 1))
        self.assertEqual(counts["status"], "review")
        self.assertEqual(scan.summary(self.row, frames[:1], 1)["status"], "lobby")
        self.assertEqual(scan.summary(self.row, frames[:2], 2)["status"], "review")

    def test_missing_frames_fail(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            scan.summary(self.row, [mock_frame(0)], 2)
        with self.assertRaises(ValueError):
            scan.summary(self.row, [], 0)

    def test_events_keep_first_last_and_split_conflicts(self):
        frames = [mock_frame(i, menu=(33 <= i < 36), both=(33 <= i < 37)) for i in range(37)]
        spans, picks = review.excerpts("example", frames)
        self.assertEqual([(s["event"], s["start"], s["last"]) for s in spans],
                         [("missing", 0, 32), ("color", 33, 35), ("missing_with_color", 36, 36)])
        self.assertTrue({0, 15, 30, 32, 34, 36} <= picks.keys())
        self.assertTrue(all(0 <= i < len(frames) for i in picks))
        self.assertEqual(sum(s["yellow_purple"] for s in spans), 4)

    def test_empty_event_list(self):
        spans, picks = review.excerpts("sample", [mock_frame(0)])
        self.assertEqual((spans, list(picks)), ([], [0]))

    def test_gallery_rejects_skipped_frame(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "frames.csv"
            scan.write(path, [mock_frame(0), mock_frame(2)])
            with self.assertRaisesRegex(ValueError, "Invalid"):
                review.read_frames(path)

    def test_template_is_local_and_escapes_script_terminator(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            review.render(folder, [dict(label="</script><script>alert()")], {})
            html = (folder / "review.html").read_text()
            self.assertNotIn("__DATA__", html)
            self.assertNotIn("</script><script>alert()", html)
            self.assertIn("recordings.csv", html)


if __name__ == "__main__":
    unittest.main()
