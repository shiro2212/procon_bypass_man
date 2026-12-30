"""Short, independent reference intervals for offline v40 scoring only.

Every local ID starts at a fixed reference box.  Propagated boxes are estimates,
not new ground truth.  They never enter target selection or cross an anchor gap.
"""
from collections import defaultdict
from itertools import combinations

import cv2 as cv
import numpy as np

from enemy_validation import require


RADIUS = 15


def _frame(frames, i):
    try:
        image = frames[i]
    except (KeyError, IndexError):
        return None
    if image is None:
        return None
    require(image.shape == (540, 960) and image.dtype == np.uint8, "Expected half-size grayscale frame")
    return image


def _patch(image, center, size):
    # Boxes use pixel edges, getRectSubPix uses pixel centers.
    return cv.getRectSubPix(image, tuple(map(int, size)), tuple(center - .5))


def _chip(image, center, size):
    patch = _patch(image, center, np.maximum(2, np.rint(.80 * size)))
    return cv.resize(patch, (24, 24), interpolation=cv.INTER_LINEAR)


def _similar(a, b, floor):
    return float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0]) >= floor


def _flow(a, b, size):
    """Find a common motion supported by well-spread interior corners."""
    origin = (np.array(a.shape[::-1]) - 1) / 2
    mask = np.zeros_like(a)
    cv.ellipse(mask, tuple(np.rint(origin).astype(int)), tuple(np.rint(.39*size).astype(int)),
               0, 0, 360, 255, -1)
    p = cv.goodFeaturesToTrack(a, 40, .012, max(1.5, min(size)/12), mask=mask, blockSize=3)
    if p is None or len(p) < 4:
        return None
    width = 9 if min(size) < 16 else 13
    params = dict(winSize=(width, width), maxLevel=2,
                  criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, .01))
    q, ok, err = cv.calcOpticalFlowPyrLK(a, b, p, None, **params)
    back, good, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **params)
    valid = ((ok[:, 0] != 0) & (good[:, 0] != 0) & (err[:, 0] < 27)
             & (np.linalg.norm((back-p)[:, 0], axis=1) <= 1.1))
    minimum = max(4, len(p)*.5)
    if valid.sum() < minimum:
        return None
    delta = (q-p)[:, 0]
    shift = np.median(delta[valid], axis=0)
    keep = valid & (np.linalg.norm(delta-shift, axis=1) <= max(1.8, .06*min(size)))
    if keep.sum() < minimum:
        return None
    points = p[keep, 0] - origin
    if np.any(np.ptp(points, axis=0) < .24*size):
        return None
    # Isotropic scale about the object center. Reject abrupt scale changes.
    offsets = points - points.mean(axis=0)
    factor = np.sum(offsets*delta[keep]) / np.sum(offsets**2)
    if not np.isfinite(factor) or abs(factor) > .12:
        return None
    return np.median(delta[keep] - factor*points, axis=0), 1 + factor


def _step(previous, current, state):
    center, size, velocity, original, ref, last = state
    if min(size) < 6 or last.std() < 10:
        return None
    crop = np.ceil(size).astype(int) + 48
    predicted = center + velocity
    change = _flow(_patch(previous, center, crop), _patch(current, predicted, crop), size)
    if change is None:
        return None
    residual, scale = change
    now = predicted + residual
    extent = size * scale
    limit = max(10, min(36, .7*size[1]))
    if (np.linalg.norm(now-center) > limit or np.linalg.norm(residual) > limit
            or not .7 <= extent[1]/original[1] <= 1.4
            or np.any(now < extent/2) or np.any(now + extent/2 > (960, 540))):
        return None
    chip = _chip(current, now, extent)
    # Do not update the original appearance, even on highly confident steps.
    if chip.std() < 10 or not _similar(last, chip, .65) or not _similar(ref, chip, .52):
        return None
    return now, extent, now-center, original, ref, chip


def _ambiguous(a, b):
    # Stop both extensions if their centers enter the same box.
    return np.all(np.abs(a[0] - b[0]) <= np.maximum(a[1], b[1]) / 2)


def _record(window, anchor, index, offset, state):
    center, size = state[:2]
    x, y = 2*center - size
    u, v = 2*center + size
    return dict(window=window, frame=anchor+offset, anchor=anchor, ref=f"{window}-{anchor}-{index}",
                x1=float(x), y1=float(y), x2=float(u), y2=float(v), offset=offset)


def build(window, frames, truth):
    """Use only this window's half-size gray images and fixed 1080p annotations.

    IDs are one-based enemy ordinals within each annotated frame. Unclear and
    empty annotations never seed intervals. No interpolation across lost frames.
    """
    groups = defaultdict(list)
    for row in truth:
        require(row["window"] == window, "Unexpected reference window")
        if row["status"] == "enemy":
            x, y, u, v = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            require(0 <= x < u <= 1920 and 0 <= y < v <= 1080, "Invalid reference box")
            groups[int(row["frame"])].append((np.array([x+u, y+v])/4, np.array([u-x, v-y])/2))

    result = []
    for anchor, boxes in sorted(groups.items()):
        image = _frame(frames, anchor)
        require(image is not None, "Missing fixed reference frame")
        initial = {}
        for index, (center, size) in enumerate(boxes, 1):
            chip = _chip(image, center, size)
            state = center, size, np.zeros(2), size, chip, chip
            initial[index] = state
            result.append(_record(window, anchor, index, 0, state))
        for sign in (-1, 1):
            previous, active = image, initial
            for distance in range(1, RADIUS+1):
                offset = sign*distance
                current = _frame(frames, anchor+offset)
                if current is None:
                    break
                proposed = {}
                for index, state in active.items():
                    update = _step(previous, current, state)
                    if update is not None:
                        proposed[index] = update
                collisions = set()
                for i, j in combinations(proposed, 2):
                    if _ambiguous(proposed[i], proposed[j]):
                        collisions.update((i, j))
                active = {i: s for i, s in proposed.items() if i not in collisions}
                if not active:
                    break
                result.extend(_record(window, anchor, i, offset, s) for i, s in active.items())
                previous = current
    return sorted(result, key=lambda r: (r["frame"], r["ref"]))
