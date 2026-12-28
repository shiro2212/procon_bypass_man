"""D1 integration with synthetic views, tracker failures and v1 numeric logs."""
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from gyro_d1_tracking_test import background, overlays, rotate_view, shift
from adaptive import AdaptiveTracker
from measure import Frame, evaluate, group_summary
from evidence import evidence
from review import review

cv2.setNumThreads(2)


def series():
    return [Frame(i/60, i/60, -min(max(0, i-15), 5)*4., 0, 1., 0, i/60)
            for i in range(-48, 151)]


class AdaptiveTest(unittest.TestCase):
    def test_deferred_anchor_matches_immediate_on_every_frame(self):
        bg = background(2026)
        ref = overlays(bg.copy())
        immediate, later = AdaptiveTracker(ref), AdaptiveTracker(ref)
        self.assertFalse(immediate.defer_anchor)
        later.defer_anchor = True
        for i in range(30):
            k = min(i, 6)
            frame = overlays(rotate_view(bg, 90, -32*k/6, 29*k/6), moved=k > 0)
            before = later.steps
            self.assertEqual(immediate.measure(frame), later.measure(frame))
            self.assertEqual(later.steps, before)
            self.assertEqual((immediate.reason, immediate.check_px), (later.reason, later.check_px))
            later.finish_frame()
            later.finish_frame()  # one promotion per frame at most
            self.assertEqual((immediate.steps, immediate.level, immediate.method),
                             (later.steps, later.level, later.method))
            np.testing.assert_array_equal(immediate.to_anchor, later.to_anchor)
            np.testing.assert_array_equal(immediate.origin, later.origin)
        self.assertGreater(later.steps, 1)

    def test_deferred_anchor_still_checks_the_reference_before_returning(self):
        bg = background(44)
        tracker = AdaptiveTracker(bg)
        tracker.defer_anchor = True
        frame = shift(bg, 14, 0)
        tracker.fixed.measure = lambda _: (-14., 0., .9)
        self.assertEqual(tracker.measure(frame)[2], 0.)
        self.assertEqual(tracker.reason, "disagreement")
        tracker.finish_frame()
        self.assertEqual(tracker.steps, 0)
        tracker.fixed.measure = lambda _: (14., 0., .9)
        self.assertGreaterEqual(tracker.measure(frame)[2], .5)
        with self.assertRaises(RuntimeError):
            tracker.measure(frame)
        tracker.finish_frame()
        self.assertEqual(tracker.steps, 1)

    def test_reference_audit_only_records_one_candidate_per_frame(self):
        bg = background(19)
        tracker = AdaptiveTracker(bg)
        anchor = tracker.anchor
        link = np.eye(3)
        link[:2, 2] = (1., -2.)
        anchor.estimate = lambda _: (link, .5, "ok")
        tracker.fixed.measure = Mock(side_effect=[(-4., 8., .9), (0., 0., 0.)])
        for count, expected in enumerate([(-4., 8., .9), (None, None, 0.)], 1):
            self.assertEqual(tracker.measure(bg), (1., -2., .5))
            self.assertIsNone(tracker.direct_quality)
            # Even a severe mismatch is diagnostic only; a failed match
            # must not cause another probe of the same frame either.
            for _ in range(2):
                self.assertIsNone(tracker.audit_reference(bg))
            self.assertEqual(tracker.fixed.measure.call_count, count)
            self.assertEqual((tracker.direct_dx, tracker.direct_dy, tracker.direct_quality), expected)
            self.assertEqual((tracker.local_dx, tracker.local_dy, tracker.local_quality), (1., -2., .5))
            self.assertEqual((tracker.count, tracker.method, tracker.reason), (count, "local", "ok"))
            self.assertEqual((tracker.steps, tracker._conflicts, tracker.check_px), (0, 0, None))
            self.assertIs(tracker.anchor, anchor)
            np.testing.assert_array_equal(tracker.to_anchor, np.eye(3))
        self.assertEqual(tracker.measure(bg), (1., -2., .5))
        self.assertIsNone(tracker.direct_quality)
        self.assertEqual(tracker.fixed.measure.call_count, 2)

    def test_reference_audit_skips_ineligible_or_already_checked_frames(self):
        bg = background(19)
        tracker = AdaptiveTracker(bg)
        tracker.fixed.measure = Mock(return_value=(2., 3., .9))
        for usable, method, reason, quality, direct in [
            (False, "local", "ok", .9, None), (True, "fixed", "ok", .9, None),
            (True, "lost", "ok", .9, None), (True, "local", "split", .9, None),
            (True, "local", "ok", None, None), (True, "local", "ok", .49, None),
            (True, "advance", "ok", .9, .95), (True, "local", "ok", .9, 0.),
        ]:
            tracker.usable, tracker.method, tracker.reason = usable, method, reason
            tracker.local_quality, tracker.direct_quality = quality, direct
            tracker.audit_reference(bg)
            self.assertEqual(tracker.direct_quality, direct)
        tracker.fixed.measure.assert_not_called()
        tracker.method, tracker.direct_quality = "advance", None
        tracker.audit_reference(bg)
        tracker.fixed.measure.assert_called_once_with(bg)

    def test_signed_candidates_survive_disagreement_and_reset_each_frame(self):
        bg = background(19)
        tracker = AdaptiveTracker(bg)

        def candidates():
            return (tracker.local_dx, tracker.local_dy, tracker.local_quality,
                    tracker.direct_dx, tracker.direct_dy, tracker.direct_quality, tracker.check_px)

        self.assertEqual(candidates(), (None,) * 7)
        # Simulate a previous anchor. The desired observation is cumulative
        # native background displacement, not the most recent link alone.
        tracker.to_anchor[0, 2] = -10.
        tracker.origin = np.array([-10., 0.])
        tracker.level = .7
        link = np.eye(3)
        link[:2, 2] = (-12., 3.)
        tracker.anchor.estimate = lambda _: (link, .9, "ok")
        tracker.fixed.measure = lambda _: (-19., -1., .8)
        self.assertEqual(tracker.measure(bg), (0., 0., 0.))
        self.assertEqual(tracker.reason, "disagreement")
        self.assertEqual(candidates(), (-22., 3., .9, -19., -1., .8, 5.))

        # A failed retry has quality zero and no measured coordinates.
        link[:2, 2] = (2., -1.)
        tracker.fixed.measure = lambda _: (0., 0., 0.)
        self.assertEqual(tracker.measure(bg), (-8., -1., .7))
        self.assertEqual(candidates(), (-8., -1., .9, None, None, 0., None))
        # A skipped probe has no quality value either.
        self.assertEqual(tracker.measure(bg), (-8., -1., .7))
        self.assertEqual(candidates(), (-8., -1., .9, None, None, None, None))

        tracker.anchor.estimate = lambda _: (None, 0., "forward")
        tracker.fixed.measure = lambda _: (0., 0., .95)
        self.assertEqual(tracker.measure(bg), (0., 0., .95))
        self.assertEqual(candidates(), (None, None, 0., 0., 0., .95, None))
        tracker.anchor.estimate = lambda _: (None, 0., "split")
        self.assertEqual(tracker.measure(bg), (0., 0., 0.))
        self.assertEqual(candidates(), (None, None, 0., None, None, None, None))
        tracker.usable = False
        self.assertEqual(tracker.measure(bg), (0., 0., 0.))
        self.assertEqual(candidates(), (None,) * 7)

    def test_lost_initial_reference_and_stable_tail(self):
        bg = background(2026)
        for sign in (-1, 1):
            tracker = AdaptiveTracker(overlays(bg.copy()))
            tracker.fixed.measure = lambda _: (0., 0., 0.)
            for dx in range(0, 61, 6):
                frame = overlays(rotate_view(bg, 90, sign*dx, 0), moved=True)
                x, y, q = tracker.measure(frame)
                self.assertGreaterEqual(q, .5, (sign, dx, tracker.reason))
                self.assertLess(np.hypot(x - sign*dx, y), 1.0)
            count = tracker.steps
            self.assertTrue(3 <= count <= tracker.MAX_LINKS)
            self.assertEqual(tracker.measure(np.zeros_like(frame))[2], 0.)
            self.assertEqual(tracker.measure(background(15))[2], 0.)
            for _ in range(35):
                x, y, q = tracker.measure(frame)
                self.assertGreaterEqual(q, .5)
                self.assertLess(np.hypot(x - sign*60, y), 1.)
            self.assertEqual(count, tracker.steps)

    def test_split_and_conflicts(self):
        bg = background(44)
        tracker = AdaptiveTracker(bg)
        split = shift(bg, 6, 0)
        split[:, 960:] = shift(bg, -6, 0)[:, 960:]
        self.assertEqual(tracker.measure(split)[2], 0.)
        self.assertEqual(tracker.reason, "split")
        tracker.fixed.measure = lambda _: (-14., 0., .9)
        for _ in range(2):
            self.assertEqual(tracker.measure(shift(bg, 14, 0))[2], 0.)
            self.assertEqual(tracker.reason, "disagreement")
        self.assertEqual(tracker.steps, 0)
        frames = series()
        for f in frames[80:82]:
            f.quality, f.reason = 0, "disagreement"
        self.assertEqual(evaluate(1, frames, 1920).reason, "追跡方式の不一致")

    def test_repeated_pattern_has_no_unique_match(self):
        tile = np.random.default_rng(42).integers(0, 255, (24, 32), dtype=np.uint8)
        reference = np.tile(tile, (45, 60))
        tracker = AdaptiveTracker(reference)
        self.assertEqual(tracker.measure(np.roll(reference, 9, axis=1))[2], 0.)
        self.assertEqual(tracker.reason, "ambiguous")

    def test_fixed_fallback_does_not_promote(self):
        bg = background(45)
        tracker = AdaptiveTracker(bg)
        tracker.anchor.estimate = lambda _: (None, 0., "forward")
        x, y, q = tracker.measure(shift(bg, 16, 0))
        self.assertGreaterEqual(q, .5)
        self.assertAlmostEqual(x, 16., delta=.25)
        self.assertEqual((tracker.steps, tracker.method), (0, "fixed"))

    def test_missing_tail_and_motion_before_cue(self):
        frames = series()
        self.assertTrue(evaluate(1, frames, 1920).valid)
        self.assertIn("+240px/s", evaluate(1, frames, 1920).note)
        for f in frames[-12:]:
            f.quality = 0
        item = evaluate(1, frames, 1920)
        self.assertFalse(item.valid)
        self.assertIn("欠測", item.note)
        frames = series()
        for f in frames:
            if f.t >= -4/60:
                f.x = -20
        self.assertFalse(evaluate(1, frames, 1920).valid)
        self.assertIn("欠測", evidence(frames, 1920))

    def test_old_csv_unmodified_and_invalid_rows(self):
        header = ("trial,width,height,pts_s,received_mono_s,cue_mono_s,relative_pts_s,"
                  "background_dx_px,background_dy_px,quality,drops\n")
        rows = "".join(f"1,1920,1080,{f.pts},{f.received},0,{f.t},{f.x},0,"
                       f"{0 if .7 < f.t < 1.4 else 1},0\n" for f in series())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frames.csv"
            path.write_text(header+rows)
            results = review(path)
            self.assertEqual(path.read_text(), header+rows)
            self.assertIn("+20.00px", results[0].note)
            self.assertFalse(results[0].valid)
            self.assertIn("保留", group_summary(results)[0])
            for text in ("", rows.replace("1920", "0", 1), rows.replace("1,", "9,", 1),
                         rows.replace("-20.0,", "nan,", 1), rows.replace("1080,", "1080,1", 1)):
                path.write_text(header+text)
                with self.assertRaises(ValueError):
                    review(path)


def benchmark():
    bg = background(2026)
    ref = overlays(bg.copy())
    views = {dx: overlays(rotate_view(bg, 90, dx, 0), moved=True)
             for dx in range(-60, 61, 6)}
    times, errors, updates = [], [], []
    for end in (-24, 24, -42, 42, -60, 60):
        tracker = AdaptiveTracker(ref)
        for i in range(-48, 151):
            dx = int(np.sign(end)) * min(abs(end), 6*max(0, i-20))
            start = perf_counter_ns()
            x, y, q = tracker.measure(views[dx])
            times.append((perf_counter_ns()-start)/1e6)
            if tracker.method == "advance":
                updates.append(times[-1])
            if q >= .5:
                errors.append(np.hypot(x-dx, y))
    print(f"1920x1080 six synthetic pans, 90 deg FOV, valid {len(errors)}/{len(times)}, "
          f"center error mean {np.mean(errors):.3f} max {max(errors):.3f} px")
    for label, data in (("all", times), ("new anchors", updates)):
        print(f"{label} n={len(data)} p50/p95/max ms", np.round(np.percentile(data, [50,95,100]), 3))


def benchmark_deferred():
    """Alternate both paths on equal 1080p inputs. No hardware or SSH."""
    bg = background(2026)
    ref = overlays(bg.copy())
    times = {False: [], True: []}
    for x, y in ((32,-29), (-32,29), (60,0), (-60,0), (0,28), (0,-38)):
        frames = [overlays(rotate_view(bg, 90, x*i/8, y*i/8), moved=True)
                  for i in range(1, 9)]
        for rep in range(6):
            pair = [AdaptiveTracker(ref), AdaptiveTracker(ref)]
            pair[1].defer_anchor = True
            for i, frame in enumerate(frames):
                results = []
                for tracker in pair[::1 if (i+rep) % 2 else -1]:
                    start = perf_counter_ns()
                    result = tracker.measure(frame)
                    ready = perf_counter_ns()
                    if tracker.defer_anchor:
                        tracker.finish_frame()
                    end = perf_counter_ns()
                    results.append((result, tracker.method, tracker.check_px, tracker.reason))
                    if tracker.method == "advance":
                        times[tracker.defer_anchor].append(((ready-start)/1e6, (end-start)/1e6))
                if results[0] != results[1]:
                    raise AssertionError((x, y, rep, i, results))
    for deferred, values in times.items():
        print(f"defer_anchor={deferred} advances={len(values)} p50/p95/max ms (decision, total)")
        print(np.round(np.percentile(values, [50,95,100], axis=0), 3))


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    elif sys.argv[1:] == ["--benchmark-deferred"]:
        benchmark_deferred()
    else:
        unittest.main()
