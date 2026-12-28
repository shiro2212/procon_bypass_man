"""Offline yellow practice-balloon proposals, without stripe or seam matching.

These are hypotheses for evaluation on stills. No tracking, device I/O,
or controller output. The score distinguishes a proposal from a confirmed
observation and is not an estimated probability.
"""
from math import hypot

import cv2 as cv
import numpy as np

from selection import Detection


def _feet(mask, x, bottom, w, h):
    """Recover a detached, short band of yellow feet below a shaded base."""
    strip = mask[bottom:bottom+round(.30*h), x:x+w]
    rows = np.flatnonzero(np.count_nonzero(strip, axis=1) >= .25*w)
    if (len(rows) < .03*h or rows[0] > .15*h or rows[-1] >= len(strip)-1
            or rows[-1]-rows[0] > .15*h):
        return 0
    pixels = np.nonzero(strip[rows])[1]
    if abs(float(np.mean(pixels))-w/2) > .20*w:
        return 0
    return int(rows[-1])+1


def _silhouette(component, yellow, hsv):
    """Allow missing pixels in the middle, but require a crown and base."""
    h, w = component.shape
    fill = np.count_nonzero(component, axis=1)/w
    tip = fill[:round(.08*h)].mean()
    head = fill[round(.10*h):round(.30*h)].mean()
    core = fill[round(.30*h):round(.70*h)].mean()
    base = fill[round(.70*h):round(.92*h)].mean()
    bottom = fill[round(.92*h):].mean()
    if (tip > .55 or tip > .90*head or head < .30 or core < .26
            or base < .40 or bottom < .20 or base < .65*core):
        return False
    # A plain vertical oval narrows symmetrically at both ends. Reject a
    # solid middle without the wide lower body of a tapered target.
    if core > .90 and base < .90*core and abs(bottom-tip) < .12 and (
            np.count_nonzero(component & yellow) >= .95*np.count_nonzero(component)):
        return False
    # Walls and labels can survive morphological closing. Inspect original
    # pixels as well, requiring saturated material and a lit crown.
    inside = (yellow & component) > 0
    n = h//4
    crown = hsv[:n, :, 2][inside[:n]]
    if len(crown) < .04*h*w or np.count_nonzero(inside) < .29*h*w:
        return False
    return np.median(hsv[:, :, 1][inside]) >= 110 and np.percentile(crown, 95) >= 150


def shape_candidates(bgr, existing):
    """Yield extra boxes in 1080p pixels. Never move a previous detection."""
    if (not isinstance(bgr, np.ndarray) or bgr.shape != (1080, 1920, 3)
            or bgr.dtype != np.uint8):
        raise ValueError("1920×1080のBGRカラー画像が必要です。")
    occupied = list(existing)
    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    yellow = cv.inRange(hsv, (12, 61, 58), (39, 255, 255))
    yellow &= cv.inRange(cv.subtract(cv.extractChannel(bgr, 1), cv.extractChannel(bgr, 0)), 23, 255)
    # Bridge narrow stripes vertically. Remove thin horizontal links between
    # stacked or neighboring targets before measuring their silhouettes.
    joined = cv.morphologyEx(yellow, cv.MORPH_CLOSE, np.ones((11, 5), np.uint8))
    joined = cv.morphologyEx(joined, cv.MORPH_OPEN, np.ones((1, 5), np.uint8))
    for contour in cv.findContours(joined, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv.boundingRect(contour)
        if not (50 <= h <= 330 and .35 <= w/h <= .85 and cv.contourArea(contour) >= .40*w*h):
            continue
        # The color mask often loses a few pixels around the bottom rim.
        extra = max(round(.05*h), _feet(yellow, x, y+h, w, h))
        height = h+extra
        cx, cy = x+w/2, y+height/2
        if y == 0 or y+height >= 1080:
            continue
        if not (60 <= height <= 330 and 192 <= cx <= 1728 and 108 <= cy <= 972):
            continue
        if any(hypot(cx-d.x, cy-d.y) < .40*max(height, d.h) for d in occupied):
            continue
        region = np.s_[y:y+h, x:x+w]
        component = np.zeros((h, w), np.uint8)
        cv.drawContours(component, [contour], -1, 255, cv.FILLED, offset=(-x, -y))
        component &= joined[region]
        if _silhouette(component, yellow[region], hsv[region]):
            box = Detection(cx, cy, w, height, .75)
            occupied.append(box)
            yield box
