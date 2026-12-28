"""Offline synthetic tests for pairwise flow. Add --benchmark to time the estimator."""

from pathlib import Path
import sys
from time import perf_counter_ns
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from flow import Relative
from gyro_d1_tracking_test import background, overlays, rotate_view, shift


cv2.setNumThreads(2)
STEPS = [(0, 0), (0.25, -0.5), (1, -1), (-3.75, 1.25), (8, -5), (-10, 12),
         (0, -15), (15, 0), (-15, -12), (40, 0), (-40, 20), (60, 0), (-80, 0), (80, 0)]


def displacement(matrix, image):
    center = np.float64(image.shape[::-1]) * 0.5
    return cv2.perspectiveTransform(center.reshape(1, 1, 2), matrix)[0, 0] - center


class RelativeTest(unittest.TestCase):
    def accepted(self, estimator, frame, expected, tolerance=0.45):
        h, q, reason = estimator.estimate(frame)
        self.assertEqual(reason, "ok", (expected, q))
        self.assertTrue(0.5 <= q <= 1)
        self.assertEqual(h.shape, (3, 3))
        self.assertEqual(h.dtype, np.float64)
        self.assertTrue(np.isfinite(h).all())
        self.assertAlmostEqual(h[2, 2], 1.0)
        self.assertLess(np.linalg.norm(displacement(h, frame) - expected), tolerance)
        return h

    def rejected(self, estimator, frame):
        h, q, reason = estimator.estimate(frame)
        self.assertIsNone(h, (h, q, reason))
        self.assertEqual(q, 0.0)
        self.assertTrue(reason and reason.isascii() and reason != "ok")

    def test_rotation_with_static_hud_and_moving_foreground(self):
        bg = background(2026)
        reference = overlays(bg.copy())
        pair = Relative(reference)
        self.assertTrue(pair.ready)
        reference.fill(128)  # callers may reuse their own video decode buffer
        for fov in (65, 90):
            for xy in STEPS:
                with self.subTest(fov=fov, xy=xy):
                    frame = overlays(rotate_view(bg, fov, *xy), moved=True)
                    self.accepted(pair, frame, xy)

    def test_native_pixels_and_direction(self):
        for height, width in ((1080, 1920), (720, 1280), (479, 853), (360, 640)):
            bg = background(7, height, width)
            pair = Relative(bg)
            xy = (-8.25, 6.75)
            with self.subTest(shape=bg.shape):
                h = self.accepted(pair, shift(bg, *xy), xy)
                points = np.float64([[0.28, 0.32], [0.74, 0.63]]) * (width, height)
                moved = cv2.perspectiveTransform(points[None], h)[0]
                np.testing.assert_allclose(moved - points, np.tile(xy, (2, 1)), atol=0.6)

    def test_blur_noise_and_luminance_change(self):
        bg = background(43)
        pair = Relative(overlays(bg.copy()))
        frame = cv2.GaussianBlur(rotate_view(bg, 90, 12, -7), (9, 9), 2)
        noise = np.random.default_rng(5).normal(3, 5, size=bg.shape)
        noisy = np.clip(frame + noise, 0, 255).astype(np.uint8)
        self.accepted(pair, overlays(noisy, moved=True), (12, -7), tolerance=0.8)

    def test_blank_cut_occlusion_and_recovery(self):
        bg = background(42)
        flat = np.full_like(bg, 120)
        for ref in (None, flat, overlays(flat.copy()), bg.astype(np.float32), bg[:, :, None]):
            pair = Relative(ref)
            self.assertFalse(pair.ready)
            self.rejected(pair, bg)
        pair = Relative(overlays(bg.copy()))
        self.assertTrue(pair.ready)
        with self.assertRaises(AttributeError):
            pair.ready = False
        occluded = shift(bg, 10, 0)
        occluded[:, :1450] = 230
        for frame in (None, flat, overlays(flat.copy()), overlays(occluded), overlays(background(5)),
                      bg[:-2], bg[:, :, None], bg.astype(np.float32)):
            self.rejected(pair, frame)
        self.accepted(pair, overlays(shift(bg, 5, 2), moved=True), (5, 2))

    def test_split_motion_rejected(self):
        bg = background(44)
        pair = Relative(bg)
        for dx in (2, 6, 15, 40):
            a, b = shift(bg, dx, 0), shift(bg, -dx, 0)
            for axis in (0, 1):
                with self.subTest(dx=dx, axis=axis):
                    first = np.split(a, 2, axis=axis)[0]
                    second = np.split(b, 2, axis=axis)[1]
                    self.rejected(pair, np.concatenate((first, second), axis=axis))


def benchmark():
    bg = background(2026)
    reference = overlays(bg.copy())
    frames = [overlays(rotate_view(bg, 90, *xy), moved=True) for xy in STEPS]
    warmup = Relative(reference)
    for frame in frames:
        warmup.estimate(frame)
    builds, times, errors, quality = [], [], [], []
    for _ in range(10):
        for xy, frame in zip(STEPS, frames):
            start = perf_counter_ns()
            pair = Relative(reference)
            ready = perf_counter_ns()
            h, q, reason = pair.estimate(frame)
            times.append((perf_counter_ns() - ready) / 1e6)
            builds.append((ready - start) / 1e6)
            quality.append(q)
            if reason == "ok":
                errors.append(np.linalg.norm(displacement(h, frame) - xy))
    print(f"OpenCV {cv2.__version__}, requested threads=2, reported={cv2.getNumThreads()}, "
          "synthetic 1920x1080, 90 deg FOV")
    for label, data in (("reference", builds), ("estimate", times), ("both", np.add(builds, times))):
        print("%s mean %.3f ms p50 %.3f ms p95 %.3f ms" %
              (label, np.mean(data), *np.percentile(data, [50, 95])))
    print(f"accepted {len(errors)}/{len(times)}, min quality {min(quality):.3f}")
    if errors:
        print(f"mean center error {np.mean(errors):.4f} px, max {max(errors):.4f} px")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
