"""Frozen replay tests. No console, application, model or recording is opened."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch as mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
from enemy_aim_track import Target, patch
from enemy_lock_audit import delay_stats, gallery
from enemy_lock_replay import losses, pinned
from enemy_lock_score import densify, durations, extensions, matched
from enemy_lock_track import LocalTarget, support
from enemy_track import Detection


def example(x=960, y=540):
    return Detection((x-20, y-40, x+20, y+40), .5)


def point(i, ref="a", x=10):
    return dict(window="C1", frame=i, ref=ref, x1=x, x2=x+10, y1=5, y2=15)


def sample(i, value, w="C1"):
    return dict(window=w, frame=i, box=(0, 0, 10, 10) if value else None, id=value, dt=.02)


class LocalTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.scene = rng.integers(0, 256, (540, 960), np.uint8)
        self.detection = example()
        self.anchor = patch(self.scene, self.detection)

    def test_large_motion_requires_real_evidence(self):
        image = np.roll(self.scene, 20, 1)
        old, new = Target(), LocalTarget()
        for t in (old, new):
            t.update(self.scene, 1, [self.detection])
        self.assertEqual(old.update(image, 1.016, [])[2], "lost")
        self.assertEqual(old.audit["stop"], "correlation")
        identity, item, event, _ = new.update(image, 1.016, [])
        self.assertEqual((identity, item.center, event), (1, (1000, 540), "track"))
        self.assertEqual(new.audit["method"], "local")
        self.assertEqual(new.measured, 1)
        np.testing.assert_array_equal(new.template, self.anchor)

    def test_competitor_does_not_displace_visual_lock(self):
        tracker = LocalTarget()
        tracker.update(self.scene, 0, [self.detection])
        result = tracker.update(np.roll(self.scene, 20, 1), .02, [example(), example(1000)])
        self.assertEqual(result[:3], (1, example(1000), "measure"))
        self.assertEqual(tracker.measured, .02)

    def test_backward_cycle_and_unique_peak(self):
        step = example(998)
        for back in (None, example(964)):
            record = {}
            with mock("enemy_lock_track.match", side_effect=[step, back]):
                got = support(self.scene, np.roll(self.scene, 19, 1), self.detection,
                              (0, 0), self.anchor, record, [])
                self.assertIsNone(got)
                self.assertEqual(record["reject"], "reverse")

    def test_nonmatching_anchor_needs_single_detection(self):
        for candidates, expected in (([], False), ([example(1100)], False),
                                      ([example(), example(962)], False), ([example()], True)):
            audit = {}
            value = support(self.scene, self.scene, self.detection, (0, 0), 255-self.anchor, audit, candidates)
            self.assertEqual(value is not None, expected)
            if not expected:
                self.assertEqual(audit["reject"], "anchor")

    def test_blank_image_ends_lock(self):
        t = LocalTarget()
        t.update(self.scene, 1, [self.detection])
        self.assertEqual(t.update(np.zeros_like(self.scene), 1.02, [])[2], "lost")
        self.assertIsNone(t.previous)
        self.assertIsNone(t.confirmed)
        self.assertEqual(t.update(self.scene, 1.04, [self.detection])[0], 2)

    def test_two_identical_copies_are_ambiguous(self):
        old = self.scene
        current = np.zeros_like(old)
        current[:, 459:479] = old[:, 470:490]
        current[:, 481:501] = old[:, 470:490]
        audit = {}
        self.assertIsNone(support(self.scene, current, self.detection, (0, 0), self.anchor, audit, []))
        self.assertEqual(audit["reject"], "local_ambiguous")

    def test_no_rescue_on_interruption(self):
        for stamp in (.10, 0., -.10):
            t = LocalTarget()
            t.update(self.scene, 0, [self.detection])
            self.assertEqual(t.update(self.scene, stamp, [])[2], "lost")
            self.assertEqual(t.audit["stop"], "gap")

    def test_local_evidence_expires(self):
        t = LocalTarget()
        t.update(self.scene, 0, [self.detection])
        t.template = 255-t.template
        def miss(*args, audit, **kwargs):
            audit["stop"] = "correlation"
        with mock("enemy_aim_track.match", side_effect=miss), mock(
                "enemy_lock_track.support", return_value=Detection(self.detection.box, None)):
            for i in range(1, 11):
                self.assertEqual(t.update(self.scene, i*.02, [])[0], 1)
            self.assertIsNone(t.update(self.scene, .22, [])[0])
            self.assertEqual(t.audit["reject"], "stale")

    def test_no_indefinite_coasting(self):
        t = LocalTarget()
        t.update(self.scene, 0, [self.detection])
        for i in range(1, 20):
            t.update(self.scene, i/50, [])
        self.assertEqual(t.update(self.scene, .40, [])[2], "lost")
        self.assertEqual(t.audit["stop"], "timeout")

    def test_switched_on_same_frame_is_a_loss(self):
        prev = sample(19, 1)
        curr = dict(sample(20, 2), audit=dict(stop="ambiguous"))
        self.assertEqual(list(losses(41, [None]*19+[prev, curr]))[0]["reason"], "ambiguous")


class PairedTests(unittest.TestCase):
    def test_fill_short_gaps_only(self):
        out = densify({"C1": (5, 30)}, [point(11, x=30), point(5)])
        self.assertEqual(len(out), 7)
        self.assertEqual(out["C1", 8][0]["box"], [20, 5, 30, 15])
        self.assertEqual(out["C1", 11][0]["offset"], 0)
        self.assertNotIn(("C1", 4), out)

    def test_reject_bad_anchors(self):
        for bad in (point(12), point(5), point(4), point(8, x=-1), point(8, ref="b"),
                    dict(point(7), window="T1"), dict(point(7), y2=1081)):
            with self.assertRaises(ValueError):
                densify({"C1": (5, 30)}, [point(5), bad])

    def test_no_bridge_across_person_or_window(self):
        rows = [sample(0, 1), sample(1, 2), sample(2, 2), sample(3, None),
                sample(4, 2), sample(5, 2, "D1")]
        self.assertEqual([r["frames"] for r in durations(rows, lambda r:r["id"])], [1, 2, 1, 1])

    def test_extensions_require_a_new_frame(self):
        a = [sample(i, v) for i, v in enumerate([1, None, None, 2, None])]
        b = [sample(i, v) for i, v in enumerate([1, 1, 2, 2, None])]
        self.assertEqual([(r["start"], r["end"]) for r in extensions(a,b)], [(1, 1), (2, 2)])

    def test_large_or_off_center_boxes_are_not_hits(self):
        r = dict(sample(0, 1), center=(5,5), refs=[dict(ref="C", box=(0, 0, 10, 10))])
        self.assertEqual(matched(r), (1,"C"))
        self.assertIsNone(matched(dict(r, center=(10,5))))
        self.assertIsNone(matched(dict(r, box=(0, 0, 50, 50))))
        self.assertIsNone(matched(dict(r, refs=[])))

    def test_delay_counts_same_reference_and_identity(self):
        rows = [dict(sample(i, 1), center=(960,540), box=(950,520,970,560), pts=i*.02,
                     refs=[dict(ref="a",box=(950,520,970,560))]) for i in range(21)]
        s = delay_stats(rows, 41, .1, matched)
        self.assertAlmostEqual(s["aligned_same_id_s"], .02)
        rows[-1]["id"] = 2
        s = delay_stats(rows, 41, .1, matched)
        self.assertEqual(s["aligned_same_id_s"], 0)
        self.assertAlmostEqual(s["active_s"], .02)
        rows[-1]["refs"] = []
        self.assertEqual(delay_stats(rows, 41, .1, matched)["scored_s"], 0)

    def test_gallery_rejects_unmatched_or_duplicate_audit(self):
        span = dict(window="D1",start=30,end=33,frames=4,seconds=.07)
        verdict = dict(span,classification="unknown",note="A & B")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for invalid in ([dict(verdict,start=31)], [verdict,verdict]):
                with self.assertRaises(ValueError):
                    gallery(root,[span],invalid)
            gallery(root,[span],[verdict])
            page = (root/"extensions.html").read_text()
            self.assertIn("A &amp; B",page)
            self.assertIn("window=D1&amp;frame=30",page)

    def test_tamper_check(self):
        with TemporaryDirectory() as root:
            f = Path(root)/"part.csv"
            f.write_text("changed")
            with self.assertRaises(ValueError):
                pinned([f], "0"*64)


if __name__ == "__main__":
    unittest.main()
