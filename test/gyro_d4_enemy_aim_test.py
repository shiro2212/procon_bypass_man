"""Offline aim tests using synthetic arrays and short timelines only."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
from enemy_aim_changes import region, switches
from enemy_aim_replay import index, windows
from enemy_aim_score import MODES, aggregate, follow, frame_scores, inside, nearest_ref, render
from enemy_aim_track import CENTER, Target, cursor, move, nearest
from enemy_track import Detection


def box(x, y, score=.5):
    return Detection((x-20, y-40, x+20, y+40), score)


def row(i, stamp, identity=1, center=(1080, 540), forecast=None):
    return dict(frame=i, pts=stamp, id=identity, center=center, forecast=forecast)


class AimTests(unittest.TestCase):
    def setUp(self):
        self.texture = np.random.default_rng(40).integers(0, 256, (540, 960), np.uint8)

    def test_reject_unverified_window_list(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root/"extension").mkdir()
            (root/"extension/manifest.csv").write_text("unexpected")
            with self.assertRaises(ValueError):
                windows(root, root)

    def test_decode_ranges_are_disjoint(self):
        plan = dict(C1=(105, 1005), C2=(1200, 2100), D1=(30, 930))
        rows = index(plan, "C")
        self.assertEqual(len(rows), 1842)
        self.assertEqual((rows[0], rows[920], rows[921]), (("C1", 85), ("C1", 1005), ("C2", 1180)))

    def test_initial_distance_then_score(self):
        a, b, c = box(800, 550, .8), box(961, 540, .21), box(959, 540, .23)
        self.assertIs(nearest([a, b]), b)
        self.assertIs(nearest([b, c]), c)
        self.assertIsNone(nearest([]))

    def test_template_tracking_does_not_passively_snap_to_center(self):
        tracker = Target()
        tracker.update(self.texture, 1, [box(1150, 500)])
        shifted = np.roll(self.texture, 3, 1)
        identity, tracked, event, _ = tracker.update(shifted, 1.016, [box(960, 540)])
        self.assertEqual((identity, event, tracked.center), (1, "track", (1156, 500)))
        identity, tracked, event, _ = tracker.update(shifted, 1.033, [box(1156, 500), box(960, 540)])
        self.assertEqual((identity, event), (1, "measure"))

    def test_no_invented_track_on_blank_or_weak_input(self):
        tracker = Target()
        self.assertIsNone(tracker.update(None, 0, [box(970, 550, .14)])[0])
        tracker.update(self.texture, .016, [box(970, 550)])
        self.assertEqual(tracker.update(np.zeros_like(self.texture), .033, [])[2], "lost")
        self.assertEqual(tracker.update(None, .05, [])[2], "idle")

    def test_drop_stale_track_and_reset_prediction(self):
        tracker = Target()
        for i in range(25):
            identity, _, _, _ = tracker.update(self.texture, i/60, [box(910, 510)] if not i else [])
        self.assertIsNone(identity)
        identity, _, event, pred = tracker.update(self.texture, .43, [box(910, 510)])
        self.assertEqual((identity, event, pred), (2, "switch", None))
        self.assertEqual(tracker.update(self.texture, 1., [box(910, 510)])[2], "reacquire")

    def test_id_reuse_only_by_appearance_confirmation(self):
        tracker = Target()
        a = box(1200, 510)
        tracker.update(self.texture, 0, [a])
        with patch("enemy_aim_track.match", return_value=None):
            self.assertEqual(tracker.update(self.texture, .02, [a])[:3], (2, a, "switch"))

    def test_speed_limit_no_overshoot(self):
        self.assertEqual(move(CENTER, (1020, 620), .05), (981.6, 568.8))
        self.assertEqual(move(CENTER, (961, 541), .05), (961, 541))
        self.assertEqual(move(CENTER, (961, 541), 0), CENTER)

    def test_delay_nonuniform_causal_and_gap_returns(self):
        rows = [row(0, 0), row(1, .07, None), row(2, .105, None), row(3, .18, None)]
        actual = list(cursor(rows, .1))
        self.assertEqual(actual[1], (CENTER, None))
        self.assertAlmostEqual(actual[2][0][0], 960+.035*720)
        self.assertEqual(actual[2][1], 1)
        self.assertEqual(actual[3], (CENTER, None))
        self.assertEqual(actual[:3], list(cursor(rows[:3], .1)))

    def test_lead_is_optional(self):
        rows = [row(i, i/20, forecast=(840, 540)) for i in range(5)]
        self.assertGreater(list(cursor(rows, 0))[-1][0][0], 960)
        self.assertLess(list(cursor(rows, 0, predict=True))[-1][0][0], 960)

    def test_switch_candidates_exclude_window_warmup_and_long_gaps(self):
        seq = [(0, 1), (.2, 2), (.3, None), (.7, 3), (1.201, 4)]
        rows = [dict(row(i, t, k), event="switch") for i, (t, k) in enumerate(seq)]
        transitions = list(switches(rows, 2))
        self.assertEqual([(a["id"], b["id"]) for a, b in transitions], [(2, 3)])

    def test_missed_observation_cannot_be_scored_as_empty(self):
        with self.assertRaisesRegex(ValueError, "detector output"):
            follow(None, 20, 920, {})

    def test_union_nearest_and_unequal_durations(self):
        a = dict(ref="a", box=[956, 520, 970, 575], offset=0)
        b = dict(ref="b", box=[990, 500, 1060, 570], offset=0)
        self.assertEqual(nearest_ref([b, a]), a)
        self.assertTrue(inside((956, 520), a["box"]))
        self.assertFalse(inside((970, 540), a["box"]))
        rows = [dict(dt=dt, refs=refs, id=None, event="idle", count=0, box=None, aim_id=None,
                     **dict.fromkeys(MODES, point))
                for dt, refs, point in ((.02, [a, b], (1000, 540)),
                                        (.01, [dict(a, offset=1)], (800, 540)), (.04, [], CENTER))]
        frame_scores(rows)
        s = aggregate("test", rows)
        self.assertAlmostEqual(s["delayed_hit_pct"], 200/3)
        self.assertEqual((s["delayed_nearest_pct"], s["anchors"], s["scored_frames"]), (0, 1, 2))
        self.assertAlmostEqual(s["seconds"], .07)

    def test_no_reference_is_not_zero_accuracy(self):
        self.assertIsNone(aggregate("test", [])["fixed_hit_pct"])

    def test_switch_crop_in_image(self):
        for x in (15, 960, 1800):
            left, top, w, h = region(box(x, 66).box, box(1580, 991).box)
            self.assertTrue(0 <= left <= 960-w and 0 <= top <= 540-h)

    def test_gallery_encodes_data_safely(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            render(root, [dict(stage="</script>")])
            html = (root/"review.html").read_text()
            self.assertNotIn("__DATA__", html)
            self.assertNotIn(json.dumps({"stage": "</script>"}), html)


if __name__ == "__main__":
    unittest.main()
