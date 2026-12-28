"""Synthetic baseline. Run with --benchmark for 1080p measurement-only timing."""

import math
from pathlib import Path
import sys
from time import perf_counter_ns
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from tracking import Tracker


SHIFTS = [(0, 0), (0.25, -0.5), (1, -1), (-2.4, 1.75), (17.5, 0),
          (0, -32), (-48.25, -14.5), (60.5, 35.25), (-80, 54.5),
          (100, 0), (-100, 0), (100, -100), (-100, 100)]


def background(seed, h=1080, w=1920):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 215, (h // 17, w // 17), dtype=np.uint8)
    fine = rng.integers(20, 235, (h // 5, w // 5), dtype=np.uint8)
    image = cv2.addWeighted(cv2.resize(coarse, (w, h)), 0.7, cv2.resize(fine, (w, h)), 0.3, 0)
    for _ in range(45):
        x, y = rng.integers(0, (w, h))
        cv2.rectangle(image, (x, y), (x + 80, y + 90), int(rng.integers(20, 230)), 4)
    return image


def shift(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), image.shape[::-1])


def rotate_view(image, horizontal_fov, dx, dy):
    """Pinhole camera yaw then pitch with specified center displacement."""
    h, w = image.shape
    f = 0.5 * w / math.tan(math.radians(horizontal_fov) / 2)
    intrinsics = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    pitch = -math.atan(dy / f)
    yaw = math.atan(dx * math.cos(pitch) / f)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    pan = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    tilt = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    matrix = intrinsics @ tilt @ pan @ np.linalg.inv(intrinsics)
    return cv2.warpPerspective(image, matrix, (w, h))


def overlays(frame, moved=False):
    """Stationary HUD/reticle, lower silhouette and a separate moving foreground."""
    h, w = frame.shape
    x, y = w // 2, h // 2
    frame[:h // 6] = 25
    frame[h * 4 // 5:] = 205
    for i in range(0, w, 45):
        cv2.circle(frame, (i, h // 12), 18, 240, 4)
        cv2.circle(frame, (i, h * 9 // 10), 18, 20, 4)
    cv2.circle(frame, (x, y), w // 18, 255, 5)
    cv2.drawMarker(frame, (x, y), 0, cv2.MARKER_CROSS, w // 8, 5)
    cv2.ellipse(frame, (x, h * 4 // 5), (w // 7, h // 5), 0, 0, 360, 12, -1)
    x0 = int(w * (0.66 if moved else 0.19))
    y0 = int(h * (0.42 if moved else 0.25))
    shape = h // 4, w // 6
    foreground = np.random.default_rng(25).integers(0, 256, shape, dtype=np.uint8)
    frame[y0:y0+shape[0], x0:x0+shape[1]] = foreground
    return frame


class TrackingTest(unittest.TestCase):
    def assert_shift(self, tracker, current, shift_xy, tolerance=0.18):
        dx, dy, quality = tracker.measure(current)
        self.assertTrue(0.5 <= quality <= 1.0, (shift_xy, dx, dy, quality))
        self.assertLess(math.dist((dx, dy), shift_xy), tolerance, (shift_xy, dx, dy, quality))

    def test_large_and_subpixel_with_overlays(self):
        bg = background(42)
        reference = overlays(bg.copy())
        tracker = Tracker(reference)
        reference.fill(0)  # callers may reuse the capture buffer
        for xy in SHIFTS:
            with self.subTest(shift=xy):
                self.assert_shift(tracker, overlays(shift(bg, *xy), moved=True), xy)

    def test_native_coordinates_and_high_frequencies(self):
        for h, w in ((720, 1280), (479, 853), (360, 640)):
            bg = np.random.default_rng(7).integers(0, 256, (h, w), dtype=np.uint8)
            tracker = Tracker(bg)
            for xy in ((-1, 1), (2, 2), (29.5, -16.25), (-70, 33)):
                with self.subTest(size=(h, w), shift=xy):
                    self.assert_shift(tracker, shift(bg, *xy), xy)

    def test_center_under_camera_rotation(self):
        bg = background(811)
        tracker = Tracker(overlays(bg.copy()))
        for fov, limit in ((65, 50), (90, 40)):
            for xy in ((-limit, 0), (limit, 0), (0, -30), (20, 15), (-22, -18), (5, 0)):
                with self.subTest(horizontal_fov=fov, shift=xy):
                    frame = rotate_view(bg, fov, *xy)
                    self.assert_shift(tracker, overlays(frame, moved=True), xy, tolerance=0.25)

    def test_occlusion_cut_and_recovery(self):
        bg = background(22)
        tracker = Tracker(overlays(bg.copy()))
        blocked = shift(bg, 15, 17)
        blocked[:, :1400] = 100
        for bad in (np.zeros_like(bg), overlays(blocked), overlays(background(1)),
                    overlays(shift(bg, 250, -30))):
            self.assertEqual(tracker.measure(bad), (0, 0, 0))
        self.assert_shift(tracker, overlays(shift(bg, 12, -4), moved=True), (12, -4))

    def test_ambiguous_or_insufficient_scene(self):
        flat = np.full((720, 1280), 128, np.uint8)
        tile = np.random.default_rng(23).integers(0, 256, (24, 32), dtype=np.uint8)
        repeating = np.tile(tile, (30, 40))
        for bad in (flat, overlays(flat.copy()), repeating):
            self.assertEqual(Tracker(bad).measure(bad), (0, 0, 0))
        bg = background(41, 720, 1280)
        split = shift(bg, 38, 0)
        split[:, 640:] = shift(bg, -38, 0)[:, 640:]
        self.assertEqual(Tracker(bg).measure(split), (0, 0, 0))

    def test_input_contract(self):
        good = np.zeros((360, 640), np.uint8)
        tracker = Tracker(good)
        for invalid in (None, good.astype(np.float32), good[:, :, None], good[:0]):
            with self.assertRaises(ValueError):
                Tracker(invalid)
            with self.assertRaises(ValueError):
                tracker.measure(invalid)
        with self.assertRaises(ValueError):
            tracker.measure(good[1:])


def benchmark():
    bg = background(2026)
    tracker = Tracker(overlays(bg.copy()))
    frames = [overlays(shift(bg, *xy), moved=True) for xy in SHIFTS]
    for frame in frames:
        tracker.measure(frame)
    times, errors, quality = [], [], []
    for _ in range(10):
        for xy, frame in zip(SHIFTS, frames):
            start = perf_counter_ns()
            dx, dy, q = tracker.measure(frame)
            times.append((perf_counter_ns() - start) / 1e6)
            quality.append(q)
            if q >= 0.5:
                errors.append(math.dist(xy, (dx, dy)))
    print(f"OpenCV {cv2.__version__}, 1920x1080 synthetic, {len(SHIFTS)} shifts × 10, measure() only")
    print("mean %.3f ms, p50 %.3f ms, p95 %.3f ms" % (np.mean(times), *np.percentile(times, [50, 95])))
    print(f"accepted {len(errors)}/{len(times)}, min quality {min(quality):.3f}")
    if errors:
        print(f"mean error {np.mean(errors):.4f} px, max {max(errors):.4f} px")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
