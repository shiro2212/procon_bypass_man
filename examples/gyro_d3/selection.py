"""Temporal confirmation for one stationary practice target. No device I/O.

Feed every frame, including empty detections, with source PTS in seconds.
Only "locked" has a target. A blocked selection needs an explicit reset and
a new confirmation sequence. PTS continuity alone cannot detect a decoder
that repeats the same image with advancing timestamps.
"""
from collections import deque
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Real
from statistics import median
from typing import Optional


@dataclass(frozen=True)
class Detection:
    """Center and box size in input pixels, plus a detector score in [0,1]."""
    x: float
    y: float
    w: float
    h: float
    score: float


@dataclass(frozen=True)
class Selection:
    state: str
    target: Optional[Detection]
    reason: str
    count: int


def _number(v):
    try:
        return isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
    except OverflowError:
        return False


class Selector:
    """Select the nearest unambiguous center once, then check that same box.

    Thresholds are provisional. This assumes a fixed viewpoint and does not
    track moving balloons. Use a fresh instance for a different clip.
    """
    WINDOW = 5

    def __init__(self, width=1920, height=1080, *, fps=60., min_score=.70):
        if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
                or not _number(fps) or fps <= 0 or not _number(min_score) or not 0 < min_score <= 1):
            raise ValueError("映像サイズ・フレームレート・検出しきい値を確認してください。")
        self.width, self.height = width, height
        self.fps, self.min_score = float(fps), float(min_score)
        self.scale = min(width/1920, height/1080)
        self.last_pts = None
        self.reset()

    def reset(self):
        """Clear identity, without making an old PTS fresh again."""
        self._anchor = self._reason = None
        self._recent = deque(maxlen=self.WINDOW)
        self._count = 0
        self._first_frame = True

    def _block(self, reason):
        self._reason = reason
        return Selection("blocked", None, reason, 0)

    def _box(self, d):
        values = d.x, d.y, d.w, d.h, d.score
        if not all(map(_number, values)):
            raise ValueError
        box = Detection(*map(float, values))
        if not (0 <= box.x < self.width and 0 <= box.y < self.height
                and 0 < box.w <= self.width and 0 < box.h <= self.height
                and 0 <= box.score <= 1):
            raise ValueError
        return box

    def _distance(self, d):
        return hypot(d.x-self.width/2, d.y-self.height/2)

    @staticmethod
    def _near(a, b):
        # A second credible center inside the original box may be a double
        # detection. Do not resolve a contested identity by score or order.
        dx, dy = abs(a.x-b.x), abs(a.y-b.y)
        return (dx <= a.w/2 and dy <= a.h/2) or (dx <= b.w/2 and dy <= b.h/2)

    def update(self, pts, detections):
        monotone = (_number(pts) and pts >= 0 and
                    (self.last_pts is None or float(pts) > self.last_pts))
        if monotone:
            pts = float(pts)
            continuous = self._first_frame or .50 <= (pts-self.last_pts)*self.fps <= 1.55
            self.last_pts = pts
            self._first_frame = False
        if self._reason is not None:
            return self._block(self._reason)
        if not monotone or not continuous:
            return self._block("time")
        try:
            boxes = [self._box(d) for d in detections]
        except (AttributeError, TypeError, ValueError, OverflowError):
            return self._block("invalid")
        usable = [d for d in boxes if d.score >= self.min_score]
        if self._anchor is None:
            if not usable:
                return Selection("search", None, "low_score" if boxes else "empty", 0)
            usable.sort(key=self._distance)
            if len(usable) > 1 and self._distance(usable[1])-self._distance(usable[0]) <= 3*self.scale:
                return self._block("ambiguous")
            self._anchor, self._first_pts = usable[0], self.last_pts

        a = self._anchor
        matches = [d for d in usable if self._near(a, d)]
        if not matches:
            return self._block("low_score" if any(self._near(a, d) for d in boxes) else "lost")
        if len(matches) != 1:
            return self._block("ambiguous")
        current = matches[0]
        if not (.75 <= current.w/a.w <= 4/3 and .75 <= current.h/a.h <= 4/3):
            return self._block("size")
        # Compare to the first observation. A chain of small steps must not
        # walk this fixed target onto a different object.
        radius = max(1.5*self.scale, min(4*self.scale, .08*min(a.w, a.h)))
        if hypot(current.x-a.x, current.y-a.y) > radius:
            return self._block("motion")
        self._recent.append(current)
        self._count += 1
        if self._count < self.WINDOW or self.last_pts-self._first_pts < .060:
            return Selection("confirm", None, "pending", self._count)
        center = Detection(median(d.x for d in self._recent), median(d.y for d in self._recent),
                           current.w, current.h, min(d.score for d in self._recent))
        return Selection("locked", center, "stable", self._count)
