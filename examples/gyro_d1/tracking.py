"""Offline background displacement from a fixed reference. No video or device I/O."""

import cv2
import numpy as np


_REJECTED = (0.0, 0.0, 0.0)


def _validate(gray):
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("expected a nonempty HxW uint8 grayscale frame")


def _levels(gray):
    # Halving twice is faster than one 4:1 area resize on Intel OpenCV.
    fine = gray
    while max(gray.shape) > 560 and min(gray.shape) >= 128:
        fine = gray
        h, w = gray.shape
        gray = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    # Subsampled high-frequency textures otherwise fail to match for
    # translations halfway between two coarse pixels.
    return cv2.GaussianBlur(fine, (3, 3), 0), cv2.GaussianBlur(gray, (3, 3), 0.85)


class Tracker:
    """Measure background displacement at the frame center in original pixels.

    Positive x is right, positive y is down. A camera turn normally moves
    the background in the opposite direction. Quality is a heuristic in
    [0, 1], not a probability. Ignore any value below 0.5, including the
    zero displacement returned on rejection. Every measurement uses the
    original reference, so a dropout cannot cause cumulative drift.
    """

    def __init__(self, reference_gray):
        _validate(reference_gray)
        self._shape = reference_gray.shape
        self._fine, small = _levels(reference_gray)
        h, w = small.shape
        self._scale = np.array(self._shape[::-1]) / self._fine.shape[::-1]
        self._ratio = np.array(self._fine.shape[::-1]) / (w, h)
        # Leave room for movements up to 100 px on either axis plus a margin.
        rx, ry = np.ceil(112 / (self._scale * self._ratio)).astype(int)
        a, b = min(16, round(w * 0.04)), min(12, round(h * 0.05))
        self._patches = []
        centers = []
        if min(a, b) < 4:
            return

        # Keep clear of the HUD, reticle and lower central character. Each
        # patch casts one vote even when a moving object is highly detailed.
        for y in (0.28, 0.40, 0.54, 0.67):
            for x in (0.14, 0.28, 0.43, 0.57, 0.72, 0.86):
                if y > 0.4 and 0.3 < x < 0.7:
                    continue
                u, v = round(x * w) - a, round(y * h) - b
                template = small[v:v + 2*b, u:u + 2*a].copy()
                if template.std() < 3:
                    continue
                x0, y0 = np.rint((u, v) * self._ratio).astype(int)
                x1, y1 = np.rint((u + 2*a, v + 2*b) * self._ratio).astype(int)
                corners = cv2.goodFeaturesToTrack(self._fine[y0:y1, x0:x1], 5, 0.02, 6)
                if corners is None or len(corners) < 2:
                    continue
                points = corners.reshape(-1, 2) + np.float32([x0, y0])
                left, top = max(0, u - rx), max(0, v - ry)
                roi = np.s_[top:v + 2*b + ry, left:u + 2*a + rx]
                self._patches.append((template, roi, u - left, v - top, points))
                centers.append((x, y))
        self._centers = np.array(centers, dtype=np.float32)
        self._needed = max(6, len(centers) // 2 + 1)

    def _spread(self, ids):
        if len(ids) < self._needed:
            return False
        width, height = np.ptp(self._centers[ids], axis=0)
        if width < 0.4 or height < 0.25:
            return False
        hull = cv2.convexHull(self._centers[ids])
        return cv2.pointPolygonTest(hull, (0.5, 0.5), False) >= 0

    def measure(self, gray):
        """Return (dx, dy, quality), or (0, 0, 0) for insufficient consensus."""
        _validate(gray)
        if gray.shape != self._shape:
            raise ValueError("frame dimensions changed since the reference")
        if len(self._patches) < 6:
            return _REJECTED

        fine, small = _levels(gray)
        matches = []
        for i, (template, roi, u, v, _) in enumerate(self._patches):
            scores = cv2.matchTemplate(small[roi], template, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            if peak < 0.55:
                continue
            # Discard ambiguous matches on repeating textures.
            scores[max(0, y-2):y+3, max(0, x-2):x+3] = -1
            if peak - scores.max() < 0.04:
                continue
            matches.append((i, x - u, y - v, peak))
        if len(matches) < self._needed:
            return _REJECTED

        group = np.array(matches)
        ids = group[:, 0].astype(int)
        if not self._spread(ids):
            return _REJECTED

        # The wide search supplies a local starting point per feature.
        # A single fine level recovers fractional pixels without a pyramid.
        sets = [self._patches[i][-1] for i in ids]
        points = np.concatenate(sets)
        owners = np.repeat(np.arange(len(ids)), [len(s) for s in sets])
        seed = (group[:, 1:3] * self._ratio).astype(np.float32)[owners]
        tracked, status, error = cv2.calcOpticalFlowPyrLK(
            self._fine, fine, points, points + seed, winSize=(17, 17), maxLevel=0,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 14, 0.01))
        delta = tracked - points
        good = ((status.ravel() == 1) & (error.ravel() < 28) &
                (np.abs(delta - seed).max(axis=1) < 4.5))
        if good.sum() < 2 * self._needed:
            return _REJECTED

        # Camera rotation moves peripheral patches farther than the center.
        # Require a common projective motion over a majority of patches;
        # inlier counts alone could be dominated by a textured foreground.
        src, dst = points[good], tracked[good]
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 0.8, maxIters=180, confidence=0.995)
        if matrix is None or not np.isfinite(matrix).all():
            return _REJECTED
        inliers = mask.ravel().astype(bool)
        supported = np.flatnonzero(np.bincount(owners[good][inliers]) >= 2)
        if not self._spread(ids[supported]):
            return _REJECTED
        quality = float(np.median(group[supported, 3]) * np.sqrt(len(supported) / len(self._patches)))
        if quality < 0.5:
            return _REJECTED
        # Convert the reticle coordinate to OpenCV's resized pixel centers.
        center = (np.array(self._shape[::-1]) * 0.5 + 0.5) / self._scale - 0.5
        projected = cv2.perspectiveTransform(center.reshape(1, 1, 2), matrix)[0, 0]
        dx, dy = (projected - center) * self._scale
        return float(dx), float(dy), min(quality, 1.0)
