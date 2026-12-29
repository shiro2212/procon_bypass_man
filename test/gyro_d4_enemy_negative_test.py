"""Synthetic checks for hard negative selection and balanced batch scheduling."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_negative as neg
from enemy_track import Detection

BOX = [100, 100, 140, 170]
SHIFT = [110, 100, 150, 170]  # IoU 0.60
POSITIVES = [dict(filename=s, sha256="hash"+s, boxes=[BOX]) for s in ("p", "q")]


def record(name, *scores):
    return dict(filename=name, sha256="hash"+name, recording=name[0], disputed=False,
                hits=[dict(v29=s) for s in scores])


class NegativeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frames = self.root / "frames"
        self.frames.mkdir()
        strip = []
        for d in (-8, -3, 0, 3, 8):
            name = f"a_{30+d:06d}.jpg"
            payload = bytes([30+d])
            (self.frames / name).write_bytes(payload)
            strip.append(dict(filename=name, sha256=sha256(payload).hexdigest(), frame=30+d,
                              offset=d, pts=1+d/50, ms=20*d))
        key = dict(filename=strip[2]["filename"], sha256=strip[2]["sha256"])
        self.row = dict(key, recording="a", frame="30", task_frame="0", pts="1")
        draft = dict(key, hold=False, boxes=[], uncertain=[])
        self.data = [draft, draft, dict(key, frame=0, status="empty", boxes=[]),
                     dict(key, recording="a", task_frame=0, strip=strip)]

    def pool(self, index=0, **change):
        rows = {self.row["filename"]: self.row}
        entries = [[dict(item, **change) if i == index else item] for i, item in enumerate(self.data)]
        with patch.object(neg, "check_inputs", return_value=({}, rows)), \
                patch.object(neg, "load", side_effect=entries):
            return neg.empty_pool(*([self.root] * 4))

    def test_require_both_clear_drafts_and_explicit_empty_status(self):
        self.assertEqual(self.pool(), [self.row])
        for i in (0, 1):
            for change in (dict(hold=True), dict(uncertain=[BOX]), dict(boxes=[BOX])):
                with self.subTest(i=i, change=change):
                    self.assertEqual(self.pool(i, **change), [])
        for change in (dict(status="hold"), dict(status="positive"), dict(boxes=[BOX])):
            self.assertEqual(self.pool(2, **change), [])

    def test_reject_stale_export_or_inconsistent_temporal_evidence(self):
        for i in range(4):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.pool(i, sha256="stale")
        for index in (1, False):
            with self.assertRaises(ValueError):
                self.pool(2, frame=index)
        strip = self.data[3]["strip"]
        with self.assertRaises(ValueError):
            self.pool(3, strip=strip[:-1] + [dict(strip[-1], pts=1.001)])
        (self.frames / strip[-1]["filename"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.pool()

    def test_prior_positives_must_match_before_any_inference(self):
        plan = dict(selection="s", baseline="s", crop="s", checkpoint="s")
        modified = [dict(POSITIVES[0], boxes=[SHIFT]), POSITIVES[1]]
        with patch.object(neg, "digest", return_value="s"), \
                patch.object(neg, "load", side_effect=[plan, {}, modified]), \
                patch.object(neg, "teacher") as teacher, self.assertRaisesRegex(ValueError, "positive"):
            neg.mine(*([self.root] * 7), POSITIVES, "s")
        teacher.assert_not_called()

    def test_require_aligned_reactions_in_both_detectors(self):
        old, new = Detection(BOX, .10), Detection(BOX, .15)
        self.assertEqual(neg.reactions([old], [new, new]),
                         [dict(box=BOX, baseline=.10, v29=.15, agreement=1.)])
        self.assertFalse(neg.reactions([old], [Detection(SHIFT, .8)]))
        self.assertFalse(neg.reactions([Detection(BOX, .099)], [new]))
        self.assertFalse(neg.reactions([old], [Detection(BOX, .149)]))

    def test_mirror_veto_requires_two_supported_views_of_the_same_object(self):
        a = dict(box=BOX, score=.4, flip=False)
        b = dict(box=BOX, score=.25, flip=True)
        self.assertTrue(neg.disputed([a, b]))
        self.assertFalse(neg.disputed([dict(a, score=.399), b]))
        for change in (dict(box=SHIFT), dict(score=.249), dict(flip=False)):
            self.assertFalse(neg.disputed([a, dict(b, **change)]))

    def test_rank_by_strongest_alarm_and_limit_per_recording_and_total(self):
        pool = [record("a3", .7), record("a2", .8), record("a1", .2, .8),
                record("b1", .6), record("c1", .5), record("c2", .4),
                dict(record("d1", .99), disputed=True), record("d2")]
        selected = neg.choose(pool, POSITIVES)
        self.assertEqual([r["filename"] for r in selected], ["a1", "a2", "b1", "c1"])
        self.assertTrue(all(r["boxes"] == [] for r in selected))

    def test_reject_insufficient_diversity_and_positive_or_negative_duplicates(self):
        a, b = record("a1", .6), record("b1", .5)
        for pool in ([a], [a, record("a2", .4)], [a, b, a], [a, b, record("p", .7)],
                     [a, b, dict(record("c1", .4), sha256=POSITIVES[0]["sha256"])]):
            with self.subTest(pool=pool), self.assertRaises(ValueError):
                neg.choose(pool, POSITIVES)

    def test_distinct_negatives_rotate_and_flip_even_across_epoch_boundary(self):
        pool = list("abcde")
        epochs = neg.schedule(pool, 3, 5, 29)
        self.assertEqual(epochs, neg.schedule(pool, 3, 5, 29))
        self.assertEqual(len(epochs), 5)
        for epoch in epochs:
            self.assertEqual(len({name for name, flip in epoch}), 3)
        for name in pool:
            self.assertEqual([f for epoch in epochs for n, f in epoch if n == name],
                             [False, True, False])
        with self.assertRaises(ValueError):
            neg.schedule(pool, 6, 2, 29)


if __name__ == "__main__":
    unittest.main()
