"""Independent v40 scoring intervals, synthetic textures only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_aim_reference as ref


def truth(x=450, y=200, w=26, h=40, anchor=20):
    return dict(window="C1", frame=str(anchor), status="enemy",
                x1=str(x*2), y1=str(y*2), x2=str((x+w)*2), y2=str((y+h)*2))


def scene(i, objects=1):
    frame = np.zeros((540, 960), np.uint8)
    rng = np.random.default_rng(104)
    for j in range(objects):
        x = 450 + 70*j + (-1)**j * 2*(i-20)
        y = 200 + i-20
        frame[y:y+40, x:x+26] = rng.integers(0, 256, (40, 26), np.uint8)
    return frame


class ReferenceTest(unittest.TestCase):
    def test_translation_reference_and_radius(self):
        frames = {i: scene(i) for i in range(4, 37)}
        rows = ref.build("C1", frames, [truth()])
        self.assertEqual([r["offset"] for r in rows], list(range(-15, 16)))
        for r in rows:
            self.assertEqual(r["ref"], "C1-20-1")
            self.assertEqual(r["anchor"], 20)
            self.assertEqual(r["frame"], 20+r["offset"])
            self.assertAlmostEqual(r["x1"], 900 + 4*r["offset"], delta=.3)
            self.assertAlmostEqual(r["y2"], 480 + 2*r["offset"], delta=.3)

    def test_ordinal_ignores_unclear_and_empty(self):
        rows = ref.build("C1", {20: scene(20, 2), 21: scene(21, 2)},
                         [dict(truth(), status="unclear"), truth(), truth(x=520),
                          dict(window="C1", status="empty", frame="25")])
        self.assertEqual([r["ref"] for r in rows], ["C1-20-1", "C1-20-2"]*2)
        self.assertAlmostEqual(rows[2]["x1"], 904, delta=.3)
        self.assertAlmostEqual(rows[3]["x1"], 1036, delta=.3)

    def test_occlusion_stops_and_does_not_rejoin(self):
        frames = {i: scene(i) for i in range(17, 24)}
        frames[21][:] = 0
        rows = ref.build("C1", frames, [truth()])
        self.assertEqual([r["frame"] for r in rows], [17, 18, 19, 20])

    def test_gap_and_anchor_only_fallback(self):
        frames = {i: scene(i) for i in (18, 20, 22)}
        rows = ref.build("C1", frames, [truth()])
        self.assertEqual([r["frame"] for r in rows], [20])
        self.assertEqual(ref.build("C1", {}, [dict(truth(), status="unclear")]), [])

    def test_flat_or_tiny_anchor_never_hallucinates_motion(self):
        frames = {i: scene(i) for i in (19, 20, 21)}
        for box in (truth(x=300), truth(w=5)):
            rows = ref.build("C1", frames, [box])
            self.assertEqual([r["frame"] for r in rows], [20])
            self.assertEqual(rows[0]["x2"], float(box["x2"]))

    def test_competing_extensions_stop_before_identity_is_ambiguous(self):
        frames = {20: scene(20, 2), 21: scene(21, 2)}

        def collapse(previous, current, state):
            return np.array([520., 210.]), *state[1:]

        with patch.object(ref, "_step", side_effect=collapse):
            rows = ref.build("C1", frames, [truth(), truth(x=520)])
        self.assertEqual([r["frame"] for r in rows], [20, 20])

    def test_cycle_inconsistency_rejected(self):
        image = scene(20)
        calls = []

        def inconsistent(a, b, pts, initial, **options):
            calls.append(1)
            return pts + 3, np.ones((len(pts), 1), np.uint8), np.zeros((len(pts), 1))

        with patch.object(cv, "calcOpticalFlowPyrLK", side_effect=inconsistent):
            rows = ref.build("C1", {20: image, 21: image}, [truth()])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(rows), 1)

    def test_fixed_anchor_not_replaced_by_last_chip(self):
        frames = {i: scene(i) for i in (20, 21, 22)}
        with patch.object(ref, "_similar", side_effect=[True, True, True, False]) as check:
            rows = ref.build("C1", frames, [truth()])
        self.assertEqual([r["frame"] for r in rows], [20, 21])
        self.assertIs(check.call_args_list[1].args[0], check.call_args_list[3].args[0])

    def test_missing_frame_wrong_resolution_bad_box_or_window(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            ref.build("C1", {}, [truth()])
        with self.assertRaisesRegex(ValueError, "half-size"):
            ref.build("C1", {20: scene(20)[:100]}, [truth()])
        with self.assertRaisesRegex(ValueError, "box"):
            ref.build("C1", {20: scene(20)}, [truth(x=-2)])
        with self.assertRaisesRegex(ValueError, "window"):
            ref.build("C2", {20: scene(20)}, [truth()])


if __name__ == "__main__":
    cv.setNumThreads(1)
    unittest.main()
