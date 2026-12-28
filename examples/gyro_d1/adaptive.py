"""Short-baseline screen motion with bounded registration to the initial frame."""
import numpy as np

from flow import Relative
from tracking import Tracker


class AdaptiveTracker:
    """Return background dx,dy at the reference center in native pixels.

    Register intermediate views only after measured travel. A stationary
    interval cannot grow a drift term just because more frames arrived.
    No requested direction, strength, time, or expected distance is given
    to the tracker. Each cue gets its own fresh instance.
    """
    MAX_LINKS = 16

    def __init__(self, reference_gray):
        self.fixed = Tracker(reference_gray)
        # A regular grid can yield excellent optical flow in the wrong
        # direction. Check that the reference itself has unique matches.
        dx, dy, q = self.fixed.measure(reference_gray)
        self.usable = q >= .5 and np.hypot(dx, dy) < 1.
        self.anchor = Relative(reference_gray)
        self.to_anchor = np.eye(3)
        self.height, self.width = reference_gray.shape
        self.center = np.array([self.width / 2, self.height / 2, 1.0])
        self.origin = np.zeros(2)
        self.threshold = max(5., 9. * self.width / 1920)
        self.steps = 0
        self.level = 1.0
        self.count = 0
        self.method = "initial"
        self.reason = "ok"
        self._clear_candidates()
        self._conflicts = 0
        self.defer_anchor = False
        self._pending_anchor = None

    def _clear_candidates(self):
        # None means no observation. A successful zero displacement is data.
        self.check_px = None
        self.local_dx = self.local_dy = self.local_quality = None
        self.direct_dx = self.direct_dy = self.direct_quality = None

    def _position(self, h):
        point = h @ self.center
        if not np.isfinite(point).all() or abs(point[2]) < 1e-6:
            return None
        xy = point[:2] / point[2] - self.center[:2]
        self.local_dx, self.local_dy = map(float, xy)
        return xy if np.linalg.norm(xy) <= .25 * self.width else None

    def _probe(self, gray):
        x, y, q = self.fixed.measure(gray)
        self.direct_quality = float(q) if q >= .5 else 0.0
        if q >= .5:
            self.direct_dx, self.direct_dy = float(x), float(y)
        return x, y, q

    def audit_reference(self, gray):
        """Log an optional fixed-reference candidate on the frame just measured."""
        # A failed probe (quality zero) already counts. Do not retry it or
        # use this diagnostic to change tracking decisions on later frames.
        if (self.usable and self.reason == "ok" and self.method in ("local", "advance")
                and self.local_quality is not None and self.local_quality >= .5
                and self.direct_quality is None):
            self._probe(gray)

    def _direct(self, gray, reason):
        # This result is independent of the keyframes. It can fill a gap,
        # but it cannot overwrite the last confirmed registration.
        x, y, q = self._probe(gray)
        self.reason = reason
        self.method = "fixed" if q >= .5 else "lost"
        return x, y, q

    def measure(self, gray):
        if self._pending_anchor is not None:
            raise RuntimeError("前の映像の追跡基準が未更新です。")
        self.count += 1
        self._clear_candidates()
        if not self.usable:
            self.method, self.reason = "lost", "ambiguous"
            return 0., 0., 0.
        self.method, self.reason = "local", "ok"
        link, q, reason = self.anchor.estimate(gray)
        # Log the individual fit before the anchor-chain confidence cap.
        self.local_quality = float(q)
        if link is None or q < .5:
            # A positive indication of incompatible motions is stronger
            # than a plausible partial match from the fixed reference.
            if reason in ("split", "geometry", "consensus", "shape", "opencv"):
                self.method, self.reason = "lost", reason
                return 0., 0., 0.
            return self._direct(gray, reason)

        cumulative = link @ self.to_anchor
        xy = self._position(cumulative)
        if xy is None or abs(cumulative[2, 2]) < 1e-6:
            return self._direct(gray, "warp")
        travel = np.linalg.norm(xy - self.origin)
        promote = travel >= self.threshold and self.steps < self.MAX_LINKS and q >= .56
        # On a new keyframe, and occasionally while settled, compare against
        # the separate wide search when its original reference still matches.
        if promote or (self.steps and self.count % 24 == 0) or self._conflicts:
            dx, dy, direct_q = self._probe(gray)
            if direct_q >= .5:
                self.check_px = float(np.linalg.norm(xy - (dx, dy)))
                if self.check_px > max(3.0, .11 * np.linalg.norm(xy)):
                    self._conflicts += 1
                    self.method, self.reason = "lost", "disagreement"
                    return 0., 0., 0.
                self._conflicts = 0
            elif self._conflicts:
                # An isolated disagreement is diagnostic. Repeated disagreement
                # invalidates this window, even if the absolute reference is lost.
                if self._conflicts >= 2:
                    self.method, self.reason = "lost", "disagreement"
                    return 0., 0., 0.
                self._conflicts = 0

        if promote:
            # The current measurement has passed all its checks. Only the
            # construction of features for *future* frames can be deferred.
            self._pending_anchor = gray, cumulative, xy, q
            if not self.defer_anchor:
                self.finish_frame()
        return float(xy[0]), float(xy[1]), float(min(self.level, q))

    def finish_frame(self):
        """D2 may finish after sending a permit, before reusing the image."""
        if self._pending_anchor is None:
            return
        gray, cumulative, xy, q = self._pending_anchor
        self._pending_anchor = None
        candidate = Relative(gray)
        if candidate.ready:
            self.anchor = candidate
            self.to_anchor = cumulative / cumulative[2, 2]
            self.origin = xy
            self.level = min(self.level, q)
            self.steps += 1
            self.method = "advance"
