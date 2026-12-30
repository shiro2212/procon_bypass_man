"""Post-selection evidence veto and short image-only recovery for replay v42.

A hidden hypothesis never receives a synthetic detection. The v41 selector runs
unchanged, so recovery cannot bias the next measured acquisition or reset its age.
"""
from collections import deque
from math import dist, hypot

import cv2 as cv
import numpy as np

from enemy_aim_track import MAX_COAST, RETURN_GAP, patch
from enemy_lock_track import LocalTarget, support
from enemy_track import Detection
from enemy_weak import _hue_distance, _teams
from forecast import damped


def ink(image, item, teams):
    """Fractions of team ink in a 540p box. Unknown teams do not veto a detection."""
    if teams is None:
        return None
    x, y, u, v = (round(n/2) for n in item.box)
    hue, saturation, value = cv.split(cv.cvtColor(image[y:v, x:u], cv.COLOR_BGR2HSV))
    hue = hue.astype(float)
    colored = (saturation >= 95) & (value >= 76)
    own, other = teams
    ratio = lambda h, band: float(np.mean(colored & (_hue_distance(hue, h) < band)))
    return (ratio(own, 14), ratio(other, 14), ratio(other, 8), float(np.mean(value > 158)))


def veto(features):
    if features is None:
        return None
    own, enemy, core, bright = features
    if enemy < .045 or (core < .03 and own > .08):
        return "no_ink"
    # Similar hues on scenery can fill the broad band while missing the
    # team hue almost entirely. Require some narrow-band support as well.
    if enemy >= .15 and core < .20*enemy:
        return "off_hue"
    if own > .15 and own > 1.7*enemy:
        return "ally"
    if bright < .02 and enemy < .25:
        return "dark"
    return None


def locate(frame, template, center, radius, floor, margin):
    """Only consider an isolated interior peak, in half-resolution pixels."""
    h, w = template.shape
    if template.std() < 12:
        return None
    search = cv.getRectSubPix(frame, (w+2*radius, h+2*radius), center)
    scores = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
    _, best, _, (i, j) = cv.minMaxLoc(scores)
    if best < floor or min(i, j, 2*radius-i, 2*radius-j) < 1:
        return None
    cv.circle(scores, (i, j), max(3, min(w, h)//3), -1, -1)
    if best-float(scores.max()) < margin:
        return None
    return (center[0]+i-radius, center[1]+j-radius), best


class Memory:
    """Retain the last two observed appearances across a short lapse, not a cursor position."""

    def __init__(self, item, stamp, tracker, gray):
        self.item, self.stamp, self.gray = item, stamp, gray
        self.measured, self.velocity = tracker.measured, tracker.velocity
        self.anchor = tracker.template
        self.recent = patch(gray, item)
        self.probe = None

    def recover(self, gray, color, teams, stamp, audit):
        # First candidate is private. Only publish a second observation
        # consistent with the previous candidate. Never fill the gap backwards.
        candidate = self.find(gray, color, teams, stamp, audit)
        prior = self.probe
        self.probe = None
        if prior is None:
            if candidate is not None:
                self.probe = gray, candidate, self.velocity
            return None
        previous, old, velocity = prior
        step = support(previous, gray, old, velocity, self.anchor, {}, [])
        if candidate is not None and step is not None and dist(step.center, candidate.center) > .25*old.height:
            return None
        if candidate is None:
            if step is None or not self.valid_color(color, step, teams):
                return None
            candidate = step
        elif step is None and dist(candidate.center, old.center) > max(28, .6*old.height):
            self.probe = gray, candidate, self.velocity
            return None
        self.probe = gray, candidate, tuple(b-a for a,b in zip(old.center,candidate.center))
        audit.update(method="resume", elapsed=stamp-self.stamp)
        return candidate

    @staticmethod
    def valid_color(color, candidate, teams):
        features = ink(color, candidate, teams)
        if features is None or veto(features):
            return False
        own, enemy, core, bright = features
        return core >= .08 and max(.12, own) <= enemy <= .94 and bright >= .04

    def find(self, gray, color, teams, stamp, audit):
        age = stamp-self.stamp
        if not 0 < age <= .20 or stamp-self.measured > MAX_COAST or teams is None:
            return None
        delta = min(5., 60*age)
        origin = tuple(c/2 for c in self.item.center)
        center = tuple(c+.5*delta*v for c, v in zip(origin, self.velocity))
        radius = min(60, round(18+age*200))
        peaks = []
        for chip in (self.recent, self.anchor):
            found = locate(gray, chip, center, radius, .54, .055)
            if found:
                peaks.append(found)
        if not peaks:
            return None
        if len(peaks) == 2 and dist(peaks[0][0], peaks[1][0]) > .20*self.item.height:
            return None
        now, peak = max(peaks, key=lambda p:p[1])
        x, y, u, v = self.item.box
        dx, dy = (2*(a-b) for a, b in zip(now, origin))
        if (hypot(dx, dy) > 40+age*1500 or not
                (0 <= x+dx < u+dx <= 1920 and 0 <= y+dy < v+dy <= 1080)):
            return None
        candidate = Detection((x+dx, y+dy, u+dx, v+dy), None)
        chip = patch(gray, candidate)
        reverse = locate(self.gray, chip, origin, radius, .50, .04)
        if reverse is None or dist(reverse[0], origin) > 2.5:
            return None
        corr = float(cv.matchTemplate(chip, self.anchor, cv.TM_CCOEFF_NORMED)[0,0])
        if corr < .25 or not self.valid_color(color, candidate, teams):
            return None
        audit.update(recover_peak=peak, anchor=corr)
        return candidate


class Recovery:
    """Run a one-way v41 selector, then publish only an observed position."""

    def __init__(self):
        self.base = LocalTarget()
        self.memory = self.teams = self.item = None
        self.last_id = self.last = None
        self.weak = 0
        self.block = None
        self.history = deque(maxlen=9)

    def update(self, frame, stamp, detections):
        gray, color = (None, None) if frame is None else frame
        prev = self.base.previous_time
        identity, item, event, _ = self.base.update(gray, stamp, detections)
        self.audit = info = dict(self.base.audit)
        present = self.item is not None
        if prev is not None and not 0 < stamp-prev <= .05:
            self.memory = None
        if item is not None:
            if item.score is not None:
                self.teams = _teams(cv.resize(color[:60], (1920, 120)))
                self.memory = None
                self.weak, self.block = 0, None
            features = ink(color, item, self.teams)
            reason = veto(features)
            self.weak = self.weak+1 if reason else 0
            if reason and (item.score is not None or self.weak >= 2):
                self.block = reason
            if self.block:
                info.update(blocked=self.block)
                self.memory = item = None
            else:
                self.memory = Memory(item, stamp, self.base, gray)
        elif self.memory is not None:
            m = self.memory
            if stamp-m.stamp > .2 or stamp-m.measured > MAX_COAST or self.teams is None:
                self.memory = None
            else:
                item = m.recover(gray, color, self.teams, stamp, info)
                if item is not None:
                    identity = self.base.number
                    event = "resume" if not present else "track"
                    info["resumed"] = not present
        self.item = item
        if item is None:
            self.history.clear()
            return None, None, "lost" if present else "idle", None
        if identity != self.last_id:
            event = ("acquire" if self.last_id is None else "switch"
                     if stamp-self.last <= RETURN_GAP else "reacquire")
            self.history.clear()
        self.last_id, self.last = identity, stamp
        self.history.append((stamp, *item.center))
        forecast = damped(self.history, .1) if len(self.history) >= 5 else None
        return identity, item, event, forecast

    def needs_frame(self):
        return self.base.item is not None or self.memory is not None
