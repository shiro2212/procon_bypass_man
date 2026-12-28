"""Pairwise background motion for offline measurements. No capture or output."""

import cv2
import numpy as np


def _valid(image):
    return (isinstance(image, np.ndarray) and image.dtype == np.uint8 and
            image.ndim == 2 and min(image.shape) >= 96)


def _small(gray):
    while max(gray.shape) > 640 and min(gray.shape) >= 192:
        h, w = gray.shape
        gray = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(gray, (3, 3), 0.65)


def _background(xy):
    """Normalized point coordinates, before and after the proposed motion."""
    x, y = xy.T
    return ((x > 0.04) & (x < 0.96) & (y > 0.19) & (y < 0.77) &
            ((y < 0.38) | (np.abs(x - 0.5) > 0.115)) &
            ((y < 0.57) | (np.abs(x - 0.5) > 0.175)))


def _features(image):
    # Cap the number per cell so one detailed sprite cannot dominate a fit.
    h, w = image.shape
    xs = np.rint(np.linspace(0.06, 0.94, 7) * w).astype(int)
    ys = np.rint(np.linspace(0.205, 0.75, 5) * h).astype(int)
    points, cells = [], []
    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        for col, (left, right) in enumerate(zip(xs, xs[1:])):
            if row >= 2 and col in (2, 3):
                continue
            patch = image[top:bottom, left:right]
            if cv2.meanStdDev(patch)[1][0, 0] < 2.5:
                continue
            corners = cv2.goodFeaturesToTrack(patch, 8, 0.015, 5)
            if corners is not None:
                points.append(corners.reshape(-1, 2) + np.float32([left, top]))
                cells.extend([row * 6 + col] * len(corners))
    if not points:
        return np.empty((0, 2), np.float32), np.empty(0, int)
    points = np.concatenate(points)
    keep = _background(points / (w, h))
    return points[keep], np.array(cells)[keep]


def _spread(xy, cells):
    # Reject extrapolation from only one side of a split scene or a small island.
    if len(xy) < 14 or np.count_nonzero(np.bincount(cells) >= 2) < 5:
        return False
    hull = cv2.convexHull(xy.astype(np.float32))
    return cv2.contourArea(hull) >= 0.075 and cv2.pointPolygonTest(hull, (0.5, 0.5), False) >= 0


def _split(motion):
    # A small split can look like gradual zoom within the RANSAC tolerance.
    # Reject two tight clusters travelling in opposite directions along the
    # dominant axis. Smooth rotation has a continuum of velocities instead.
    axis = np.argmax(np.median(np.abs(motion), axis=0))
    along = motion[:, axis]
    lo, hi = np.percentile(along, [25, 75])
    if lo >= -0.15 or hi <= 0.15:
        return False
    distance = np.minimum(np.abs(along - lo), np.abs(along - hi))
    return np.mean(distance < min(0.4, 0.15 * (hi - lo))) > 0.7


def _sane(matrix, size):
    """Exclude singular, reflected, highly distorted or implausibly large warps."""
    if matrix is None or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-8:
        return False
    w, h = size
    corners = np.float64([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]])
    depth = 1 + corners @ (matrix[2, :2] / matrix[2, 2])
    if depth.min() < 0.55 or depth.max() > 1.8:
        return False
    result = cv2.perspectiveTransform(corners[None], matrix)[0]
    if np.linalg.norm(result[4] - corners[4]) > 0.3 * w:
        return False
    edges = result[[1, 2, 3, 0]] - result[:4]
    scales = np.linalg.norm(edges, axis=1) / (w, h, w, h)
    return (np.all((scales > 0.65) & (scales < 1.55)) and
            np.all(np.abs(edges[[0, 2], 1]) < 0.32 * w) and
            np.all(np.abs(edges[[1, 3], 0]) < 0.32 * h) and
            edges[0, 0] > 0 and edges[1, 1] > 0)


class Relative:
    """Estimate a reference→current homography in original pixel coordinates.

    Geometry is checked against the reference features on every call. A failed
    pair never changes this reference. Quality is a heuristic, not a probability.
    """

    def __init__(self, reference_gray):
        self._ready = False
        if not _valid(reference_gray):
            return
        self._shape = reference_gray.shape
        self._ref = _small(reference_gray)
        self._size = self._ref.shape[::-1]
        self._pts, self._cells = _features(self._ref)
        self._ready = _spread(self._pts / self._size, self._cells)
        # Include OpenCV resize's half-pixel origin shift for both axes.
        x, y = np.array(self._shape[::-1]) / self._size
        self._native = np.array([[x, 0, (x - 1) / 2], [0, y, (y - 1) / 2], [0, 0, 1]])
        self._small_coords = np.array([[1/x, 0, (1/x - 1) / 2], [0, 1/y, (1/y - 1) / 2], [0, 0, 1]])

    @property
    def ready(self):
        """True if reference features provide enough spatial support."""
        return self._ready

    def estimate(self, gray):
        """Return (H, quality, 'ok'), or (None, 0.0, reason) when unobservable."""
        if not self._ready:
            return None, 0.0, "reference"
        if not _valid(gray) or gray.shape != self._shape:
            return None, 0.0, "shape"
        try:
            return self._fit(_small(gray))
        except cv2.error:
            return None, 0.0, "opencv"

    def _fit(self, current):
        params = dict(winSize=(13, 13), maxLevel=4,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.01))
        dest, valid, err = cv2.calcOpticalFlowPyrLK(self._ref, current, self._pts, None, **params)
        good = (valid.ravel() == 1) & (err.ravel() < 24) & _background(dest / self._size)
        if good.sum() < 14:
            return None, 0.0, "forward"
        src, dest, cells = self._pts[good], dest[good], self._cells[good]
        back, valid, err = cv2.calcOpticalFlowPyrLK(current, self._ref, dest, None, **params)
        fb = np.linalg.norm(back - src, axis=1)
        good = (valid.ravel() == 1) & (err.ravel() < 24) & (fb < 0.8)
        src, dest, cells = src[good], dest[good], cells[good]
        if len(src) < max(14, len(self._pts) * 0.2):
            return None, 0.0, "roundtrip"
        if _split(dest - src):
            return None, 0.0, "split"

        matrix, mask = cv2.findHomography(src, dest, cv2.RANSAC, 0.8, maxIters=220, confidence=0.995)
        if not _sane(matrix, self._size):
            return None, 0.0, "geometry"
        inliers = mask.ravel().astype(bool)
        agreement = inliers.mean()
        if agreement < 0.65:
            return None, 0.0, "consensus"
        if not _spread(src[inliers] / self._size, cells[inliers]):
            return None, 0.0, "coverage"
        # Limit bias from intermittently occluded corners. Keep a wide
        # residual allowance on noisy pairs, tighten it on coherent motion.
        residual = np.linalg.norm(cv2.perspectiveTransform(src[None], matrix)[0] - dest, axis=1)
        refined = residual <= np.clip(3 * np.median(residual[inliers]), 0.12, 0.8)
        if refined.sum() >= 0.7 * inliers.sum() and _spread(src[refined] / self._size, cells[refined]):
            matrix, _ = cv2.findHomography(src[refined], dest[refined], 0)
            if not _sane(matrix, self._size):
                return None, 0.0, "geometry"
            inliers = refined
        predicted = cv2.perspectiveTransform(src[inliers][None], matrix)[0]
        error = np.median(np.linalg.norm(predicted - dest[inliers], axis=1))
        coverage = inliers.sum() / len(self._pts)
        quality = 0.55 * agreement + 0.45 * np.sqrt(coverage) - 0.35 * error
        if not np.isfinite(quality) or quality < 0.5:
            return None, 0.0, "residual"
        native = self._native @ matrix @ self._small_coords
        return native / native[2, 2], float(min(quality, 1)), "ok"
