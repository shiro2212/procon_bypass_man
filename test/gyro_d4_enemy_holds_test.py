"""Synthetic checks for the v28 hold queue. No video, model or live CVAT."""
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
import enemy_holds as holds
from enemy_mine import read


BOX = [38, 50, 66, 90]


def image(index):
    return np.full((8, 8, 3), index, np.uint8)


def decode(video, step, *, indices):
    for index in indices:
        yield index, image(index)
    yield None, [i / 60 for i in indices]


class HoldTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clips, self.out = self.root / "context", self.root / "report"
        self.drafts = self.root / "compare" / "drafts.json"
        self.drafts.parent.mkdir()
        self.path = self.root / "input.json"
        a, b = "20010101-120000", "20010102-120000"
        (self.root / "jobs.csv").write_text(f"recording,task,job\n{b},2,12\n{a},1,11\n")
        self.rows, self.work = {}, {a: {}, b: {}}
        drafts, decisions = [], []
        for recording, index, frame, held, boxes in [
                (a, 24, 0, True, []), (a, 30, 1, True, [BOX]),
                (a, 80, 2, True, []), (b, 100, 0, False, [])]:
            _, jpg = cv.imencode(".jpg", image(index), [cv.IMWRITE_JPEG_QUALITY, 96])
            name = f"{recording}_{index:06d}.jpg"
            key = dict(filename=name, sha256=sha256(jpg.tobytes()).hexdigest())
            row = dict(key, recording=recording, frame=str(index), task_frame=str(frame),
                       pts=str(index / 60))
            self.rows[name] = self.work[recording][index] = row
            drafts.append(dict(key, hold=held, boxes=boxes, uncertain=[]))
            decisions.append(dict(key, frame=frame, boxes=boxes, note="visible?",
                                  status="hold" if held else "empty"))
        self.drafts.write_text(json.dumps(drafts[::-1]))
        (self.root / "decisions.json").write_text(json.dumps(decisions))
        self.held = self.queue()
        self.ids = [dict(filename=name, sha256=r["sha256"], task=r["task"], job=r["job"],
                         task_frame=int(r["task_frame"])) for name, r in self.held.items()]

    def queue(self):
        with patch.object(holds, "check_inputs", return_value=({}, self.rows)):
            return holds.held_rows(self.root, self.root, self.root)

    def extract(self, selected):
        work = [(self.root / (name + ".mp4"), rows) for name, rows in self.work.items()]
        with patch.object(holds.context, "prepare", return_value=work), \
                patch.object(holds.context, "sample", side_effect=decode) as decoder:
            holds.context.context(self.root, self.root, [], self.clips, selected=selected,
                                  offsets=holds.OFFSETS)
        return decoder

    def test_hold_selection_is_explicit_even_for_empty_images(self):
        self.assertEqual(list(self.held), list(self.rows)[:3])
        self.assertEqual([r["before"] for r in self.held.values()], [[], [tuple(BOX)], []])
        self.assertEqual([(r["task"], r["job"]) for r in self.ids], [(1, 11)] * 3)

    def test_reject_inconsistent_previous_exports(self):
        drafts = holds.load(self.drafts)
        for index, change in [(0, dict(uncertain=[BOX])), (1, dict(hold=False)),
                              (2, dict(boxes=[])), (3, dict(sha256="stale"))]:
            updated = drafts.copy()
            updated[index] = dict(drafts[index], **change)
            self.drafts.write_text(json.dumps(updated))
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.queue()

    def test_subset_skips_unused_recording_and_deduplicates_neighbors(self):
        decoder = self.extract(set(self.held))
        decoder.assert_called_once()
        offsets = (-24, -18, -12, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 12, 18, 24)
        indices = sorted({i + d for i in (24, 30, 80) for d in offsets})
        self.assertEqual(decoder.call_args.kwargs["indices"], indices)
        records = holds.load(self.clips / "index.json")
        self.assertEqual([r["filename"] for r in records], list(self.held))
        self.assertEqual(tuple(p["offset"] for p in records[0]["strip"]), offsets)

    def test_reject_empty_unknown_or_too_early_subset(self):
        for selected in (set(), {"unknown.jpg"}):
            with self.assertRaises(ValueError):
                self.extract(selected)
        with self.assertRaisesRegex(ValueError, "earlier context"):
            holds.context.extract(Path("synthetic.mp4"), {23: {}}, self.root, offsets=holds.OFFSETS)
        self.assertFalse(self.clips.exists())

    def test_review_verifies_context_before_publishing_suggestions(self):
        self.extract(set(self.held))
        actions = [dict(row, focus=[BOX], evidence="check </script><p>", boxes=[BOX] if i < 2 else [],
                        decision=("revise", "keep", "exclude")[i]) for i, row in enumerate(self.ids)]
        self.path.write_text(json.dumps(actions[::-1]))
        records = holds.load(self.clips / "index.json")
        last = self.clips / "frames" / records[-1]["strip"][-1]["filename"]
        original = last.read_bytes()
        last.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Context image"):
            holds.review(self.held, self.clips, self.path, self.out)
        self.assertFalse(self.out.exists())
        last.write_bytes(original)
        stats = holds.review(self.held, self.clips, self.path, self.out)
        self.assertEqual(stats, dict(held=3, without_boxes=2, added=1, removed=0,
                                     decisions=dict(revise=1, keep=1, exclude=1)))
        self.assertEqual([r["decision"] for r in read(self.out / "queue.csv")],
                         ["revise", "keep", "exclude"])
        self.assertNotIn("</script><p>", (self.out / "review.html").read_text())
        self.assertFalse((self.out / "labels").exists())

    def test_suggestion_requires_evidence_and_explicit_box_change(self):
        row = next(iter(self.held.values()))
        action = dict(task_frame=0, decision="check", boxes=[], focus=[BOX], evidence="uncertain")
        self.assertEqual(holds.suggestion(row, action)["decision"], "check")
        for change in (dict(focus=[]), dict(evidence=" "), dict(boxes=[BOX]),
                       dict(decision="revise"), dict(task_frame=False), dict(decision="empty")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                holds.suggestion(row, dict(action, **change))

    def test_outcomes_require_complete_explicit_and_bound_decisions(self):
        values = ["positive", "empty", "exclude"]
        entries = [dict(row, outcome=value) for row, value in zip(self.ids, values)]
        self.path.write_text(json.dumps(entries[::-1]))
        self.assertEqual(holds.outcomes(self.held, self.path), dict(zip(self.held, values)))
        for change in (dict(outcome="pending"), dict(outcome="keep"), dict(task=2), dict(job=12),
                       dict(task_frame=1), dict(task_frame=False), dict(task=True), dict(job=11.0),
                       dict(sha256="wrong"), dict(filename="unknown.jpg")):
            self.path.write_text(json.dumps([dict(entries[0], **change), *entries[1:]]))
            with self.subTest(change=change), self.assertRaises(ValueError):
                holds.outcomes(self.held, self.path)
        for incomplete in (entries[:-1], entries + [entries[0]]):
            self.path.write_text(json.dumps(incomplete))
            with self.assertRaises(ValueError):
                holds.outcomes(self.held, self.path)


if __name__ == "__main__":
    unittest.main()
