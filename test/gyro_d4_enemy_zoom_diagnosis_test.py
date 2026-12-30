"""Fixed-input attribution tests. No recorded images, weights, training or live sources."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_zoom as zoom
import enemy_zoom_diagnosis as diag
import enemy_zoom_trace as trace
from enemy_track import Detection


def row(*box, score=.2):
    return np.array([[*box, score, 0]], dtype=np.float32)


def proposal(score):
    return dict(box=[500, 320, 528, 379], score=score)


def check(height=50, **overrides):
    colors = dict(enemy=.2, own=.1, marker=False, device=False, white=.05, area=.01,
                  dark=.15, bright=.2)
    c = dict(box=[320, 330, 342, 330+height], score=.3, colors=colors,
             votes=5, flip=.13, other=.08, full=0.)
    c.update(overrides)
    c["passed"] = zoom.accept_crop(Detection(c["box"], c["score"]), c)
    return c


class AttributionTest(unittest.TestCase):
    def test_screen_coordinates_and_letterbox(self):
        tensor = row(-1, 139, 100, 240)
        old = tensor.copy()
        a = diag.project(dict(stage="full"), tensor)
        self.assertEqual(a[0, :4].tolist(), [0., 0., 300., 300.])
        np.testing.assert_array_equal(tensor, old)

    def test_grid_mirror_and_center_scale(self):
        for stage in ("grid", "center"):
            mapped = diag.project(dict(stage=stage, tile=[20, 80, 640], flip=True),
                                  row(10, 20, 70, 90))
            self.assertEqual(mapped[0, :4].tolist(), [520., 120., 640., 260.])

    def test_strict_tile_edge_and_size(self):
        call = dict(stage="grid")
        for x, h, verdict in [(2, 18, "grid_edge"), (3, 17, "grid_size"), (3, 18, "view")]:
            arr = row(x, 20, 35, 20+h)[0]
            self.assertEqual(diag.trace_gate(call, dict(box=arr[:4]), arr), verdict)

    def test_confirmation_can_detect_a_different_enemy(self):
        raw = row(10, 20, 50, 80)[0]
        call = dict(stage="center", peak=[250, 200, 300, 260])
        self.assertEqual(diag.trace_gate(call, dict(box=raw[:4], score=.2), raw), "other_peak")

    def test_coordinate_verification_fails_for_misattributed_call(self):
        a = row(10, 20, 40, 80)
        call = dict(stage="grid", tile=[0, 0, 320], flip=False)
        d = dict(box=a[0, :4].tolist(), score=float(a[0, 4]))
        info = dict(calls=[call], full=[], center=[],
                    grid=[dict(tile=call["tile"], mirrored=False, detection=d)])
        diag.check_projection(info, [a])
        call["flip"] = True
        with self.assertRaisesRegex(ValueError, "Coordinate"):
            diag.check_projection(info, [a])

    def test_weak_survivor_does_not_hide_primary_veto(self):
        self.assertEqual(diag.classify(False, [proposal(.157)], [], [proposal(.038)]), "d4")
        self.assertEqual(diag.classify(False, [proposal(.025)], [], []), "weak")
        self.assertEqual(diag.classify(False, [proposal(.02499)], [], []), "no_candidate")
        self.assertEqual(diag.classify(False, [], [proposal(.15)], []), "d4")

    def test_competing_targets_use_one_to_one_assignment(self):
        d = proposal(.15)
        info = dict(window="H1", frame=8, truth=[d["box"], [501, 321, 529, 380]],
                    final=[d], calls=[], grid=[], center=[], audit=dict(removed=[], checks=[]))
        rows = list(diag.diagnose_frame(info, []))
        self.assertEqual([r["result"] for r, _, _ in rows], ["detected", "assignment"])

    def test_position_gate_does_not_confuse_a_nearby_box_for_a_hit(self):
        d = dict(box=[0, 0, 20, 20], score=.4)
        self.assertTrue(diag.similar([0, 0, 10, 20], [d]))
        self.assertFalse(diag.similar([0, 0, 9, 20], [d]))

    def test_sufficient_votes_but_weak_independent_support(self):
        self.assertEqual(diag.failures(check(votes=6, flip=.1008, other=.1008)), ["support"])
        self.assertEqual(diag.failures(check()), [])

    def test_low_ink_and_small_height_are_both_reported(self):
        c = check(height=19, colors=dict(check()["colors"], enemy=.049))
        reasons = diag.failures(c)
        self.assertTrue({"field", "height", "enemy_ink", "small_enemy_ink"} <= set(reasons))

    def test_no_color_measurement_is_distinct_from_weak_ink(self):
        self.assertEqual(diag.failures(check(colors=None)), ["no_features"])
        self.assertEqual(diag.failures(check(colors=dict(check()["colors"], enemy=.09))),
                         ["crop_only_ink"])

    def test_explanation_must_match_the_detector(self):
        with self.assertRaisesRegex(ValueError, "drift"):
            diag.failures(dict(check(), passed=False))

    def test_size_strata_and_candidate_counts_use_targets(self):
        row_data = dict(alias="I", ink="purple", height=75, result="detected", full=None,
                        grid=.15, center=.31, views_best=.31, fused_best=.27,
                        raw_best=.31, final_best=.27)
        sizes = {s["size"]: s for s in diag.summarize([row_data]) if s["group"] == "purple"}
        self.assertEqual(sizes["<75"]["enemies"], 0)
        self.assertEqual(sizes["75+"]["any15"], 1)
        self.assertEqual(sizes["75+"]["detected"], 1)

    def test_raw_digest_retains_duplicate_calls(self):
        a, b = row(10, 10, 50, 50), row(20, 20, 60, 60)
        info = dict(calls=[{}, {}, {}], final=[])
        target = dict(crops=2, tensor_sha256=sha256(a.tobytes()+b.tobytes()*2).hexdigest(),
                      sha256=sha256(b"[]").hexdigest())
        trace.validate(info, [a, b, b], target)
        for invalid in ([a, b, a], [a, b]):
            with self.assertRaises(ValueError):
                trace.validate(info, invalid, target)

    def test_never_overwrite_existing_results(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                trace.trace(None, None, None, None, Path(root))
            with self.assertRaises(ValueError):
                diag.analyze(None, Path(root))


if __name__ == "__main__":
    unittest.main()
