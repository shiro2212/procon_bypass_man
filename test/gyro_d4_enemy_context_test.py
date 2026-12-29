"""Temporal review checks with synthetic frames. No videos, CVAT or model needed."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_context as context
from enemy_mine import read


SMALL = [32, 36, 58, 110]
LARGE = [120, 60, 170, 135]


def image(frame):
    return np.full((8, 8, 3), frame, dtype=np.uint8)


def pts(frame):
    # A nonuniform time base exposes offsets derived from nominal FPS.
    return frame / 60 + (0.01 if frame >= 12 else 0)


def decoded(video, step, *, indices):
    for i in indices:
        yield i, image(i)
    yield None, [pts(i) for i in indices]


class ContextTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.context = self.root / "context"
        self.frames = self.context / "frames"
        self.out = self.root / "report"
        self.jobs = self.root / "jobs.csv"
        self.drafts = self.root / "drafts.json"
        self.decisions = self.root / "decisions.json"
        self.a, self.b = "20010201-123456", "20010202-123456"
        self.videos = [self.root / (name + ".mp4") for name in (self.a, self.b)]
        self.rows, self.folders = {}, {self.a: [], self.b: []}
        self.before, self.after = [], []
        for recording, index, task_frame, status in [
                (self.a, 12, 0, "positive"), (self.a, 18, 1, "hold"), (self.b, 24, 0, "empty")]:
            name = f"{recording}_{index:06d}.jpg"
            self.folders[recording].append(self.root / name)
            ok, jpg = cv.imencode(".jpg", image(index), [cv.IMWRITE_JPEG_QUALITY, 96])
            self.assertTrue(ok)
            key = dict(filename=name, sha256=sha256(jpg.tobytes()).hexdigest())
            self.rows[name] = dict(key, recording=recording, frame=str(index),
                                   pts=str(pts(index)), task_frame=str(task_frame))
            self.before.append(dict(key, boxes=[], uncertain=[SMALL], hold=False))
            self.after.append(dict(key, boxes=[], frame=task_frame, status=status,
                                   note="前後を確認 </script><b>"))
        self.before[1]["boxes"] = [LARGE]
        self.after[0]["boxes"] = [SMALL]
        self.after[1]["boxes"] = [LARGE]
        self.row = next(iter(self.rows.values()))
        self.jobs.write_text(f"recording,task,job\n{self.b},2,12\n{self.a},1,11\n")
        self.drafts.write_text(json.dumps(self.before[::-1]))
        self.decisions.write_text(json.dumps(self.after))
        (self.root / "plan.json").write_text("{}")
        (self.root / "manifest.csv").write_text("recording\n")
        for name, value in [("check_inputs", (self.folders, self.rows)),
                            ("validate_sources", self.videos)]:
            mock = patch.object(context, name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def extract(self, sample=decoded):
        with patch.object(context, "sample", side_effect=sample) as decoder:
            self.assertEqual(context.context(self.root, self.root, self.videos, self.context), 3)
        return decoder, json.loads((self.context / "index.json").read_text())

    def review(self):
        return context.review(self.root, self.root, self.context, self.drafts,
                              self.decisions, self.jobs, self.out)

    def test_prepare_requires_selected_recordings_and_valid_centers(self):
        with patch.object(context, "validate_sources", return_value=self.videos[:1]):
            with self.assertRaisesRegex(ValueError, "selected recordings"):
                context.prepare(self.root, self.root, self.videos)
        original = self.row.copy()
        for change in [dict(frame="7"), dict(frame="13"), dict(pts="nan")]:
            self.row.update(original, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                context.prepare(self.root, self.root, self.videos)

    def test_extract_shared_neighbor_once_and_use_actual_pts(self):
        decoder, records = self.extract()
        self.assertEqual(decoder.call_args_list[0].kwargs["indices"],
                         [4, 9, 10, 12, 15, 18, 20, 21, 26])
        self.assertEqual([r["filename"] for r in records], list(self.rows))
        strip = records[0]["strip"]
        self.assertEqual([p["offset"] for p in strip], [-8, -3, 0, 3, 8])
        self.assertEqual([p["ms"] for p in strip], [-143.333, -60, 0, 50, 133.333])
        self.assertEqual(strip[3]["sha256"], records[1]["strip"][1]["sha256"])
        context.verify_strip(records[0], self.row, self.frames)

    def test_extract_rejects_bad_center_or_short_decode_without_output(self):
        original = self.row.copy()
        for change in [dict(sha256="0"*64), dict(pts="0")]:
            self.row.update(original, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.extract()
            self.assertFalse(self.context.exists())
        self.row.update(original)
        with self.assertRaisesRegex(ValueError, "Missing context"):
            self.extract(lambda *args, indices: decoded(*args, indices=indices[:-1]))
        self.assertFalse(self.context.exists())

    def test_index_requires_exact_coverage_and_current_hashes(self):
        a, b, c = self.after
        self.assertEqual(context.indexed([b, c, a], self.rows)[a["filename"]], a)
        for items in [{}, [a, b], [a, a, b, c], [a, b, dict(c, filename="extra.jpg")],
                      [a, b, dict(c, sha256=a["sha256"])]]:
            with self.subTest(items=items), self.assertRaises(ValueError):
                context.indexed(items, self.rows)

    def test_strip_checks_identity_order_and_timing(self):
        _, records = self.extract()
        first = records[0]
        strip = first["strip"]
        for change in [dict(recording=self.b), dict(task_frame=1), dict(task_frame=False),
                       dict(strip=strip[:-1]), dict(strip=strip[::-1])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                context.verify_strip(dict(first, **change), self.row, self.frames)
        for index, change in [(2, dict(pts=0)), (2, dict(sha256="0"*64)),
                              (0, dict(frame=0)), (0, dict(filename="../other.jpg")),
                              (1, dict(ms=-50)), (1, dict(pts=strip[2]["pts"], ms=0)),
                              (4, dict(pts=float("inf")))]:
            record = deepcopy(first)
            record["strip"][index].update(change)
            with self.subTest(index=index, change=change), self.assertRaises(ValueError):
                context.verify_strip(record, self.row, self.frames)

    def test_compare_ignores_box_order_and_keeps_review_priority(self):
        before = dict(self.before[0], boxes=[LARGE, SMALL], uncertain=[], hold=True)
        after = dict(self.after[0], boxes=[SMALL, LARGE])
        result = context.compare(self.row, before, after)
        self.assertFalse(result["changed"])
        self.assertTrue(result["priority"])
        after.update(status="hold", boxes=[])
        self.assertTrue(context.compare(self.row, before, after)["changed"])

    def test_review_frame_must_be_an_integer_without_coercion(self):
        for value in [False, 0.0, 0.9, "0"]:
            after = dict(self.after[0], frame=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Review frame"):
                context.compare(self.row, self.before[0], after)

    def test_compare_rejects_inconsistent_decisions_and_invalid_drafts(self):
        a, b = self.before[0], self.after[0]
        for change in [dict(status="empty"), dict(status="unknown"), dict(boxes=[]),
                       dict(frame=1), dict(note=" "), dict(boxes=[SMALL, SMALL]),
                       dict(status="hold", boxes=[[0, 0, 1921, 1080]])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                context.compare(self.row, a, dict(b, **change))
        for change in [dict(hold=1), dict(uncertain=[SMALL, SMALL]), dict(boxes=None)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                context.compare(self.row, dict(a, **change), b)

    def test_review_rejects_missing_duplicate_or_invalid_jobs(self):
        self.extract()
        for rows in ["", f"{self.a},3,13", f"{self.b},1,11", f"{self.b},2,0",
                     f"{self.b},2,12\nextra,3,13"]:
            self.jobs.write_text(f"recording,task,job\n{self.a},1,11\n{rows}\n")
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "job mapping"):
                self.review()
            self.assertFalse(self.out.exists())

    def test_recordings_cannot_share_a_task_or_job_id(self):
        self.extract()
        for task, job in [(1, 12), (2, 11)]:
            self.jobs.write_text(f"recording,task,job\n{self.a},1,11\n{self.b},{task},{job}\n")
            with self.subTest(task=task, job=job), self.assertRaisesRegex(ValueError, "job mapping"):
                self.review()
            self.assertFalse(self.out.exists())

    def test_review_does_not_publish_if_last_neighbor_changed_or_linked(self):
        _, records = self.extract()
        path = self.frames / records[-1]["strip"][-1]["filename"]
        saved = path.rename(self.root / "original.jpg")
        path.symlink_to(saved)
        with self.assertRaisesRegex(ValueError, "Context image mismatch"):
            self.review()
        self.assertFalse(self.out.exists())
        path.unlink()
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Context image mismatch"):
            self.review()
        self.assertFalse(self.out.exists())

    def test_review_only_writes_drafts_and_report_never_training_labels(self):
        self.extract()
        stats = self.review()
        self.assertEqual(stats, dict(images=3, status=dict(positive=1, hold=1, empty=1),
                                     changed=1, before=1, boxes=2, small=1))
        self.assertEqual(json.loads((self.out / "summary.json").read_text()), stats)
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"summary.json", "drafts.json", "changes.csv", "review.html"})
        self.assertFalse(list(self.root.rglob("*.txt")))
        updated = json.loads((self.out / "drafts.json").read_text())
        self.assertEqual([r["filename"] for r in updated], list(self.rows))
        self.assertEqual([r["boxes"] for r in updated], [[SMALL], [LARGE], []])
        self.assertEqual([r["uncertain"] for r in updated], [[], [SMALL], []])
        self.assertEqual([r["hold"] for r in updated], [False, True, False])
        self.assertEqual([(r["task"], r["job"], r["task_frame"]) for r in
                          read(self.out / "changes.csv")],
                         [("1", "11", "0"), ("1", "11", "1"), ("2", "12", "0")])
        page = (self.out / "review.html").read_text(encoding="utf-8")
        self.assertNotIn("</script><b>", page)
        self.assertIn(r"\u003c/script>\u003cb>", page)
        with self.assertRaisesRegex(ValueError, "new output"):
            self.review()


if __name__ == "__main__":
    unittest.main()
