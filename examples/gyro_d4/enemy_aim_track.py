"""Causal single-target selection and a virtual cursor. No input or device outputs."""
from collections import deque
from math import dist, hypot
import cv2 as cv

from enemy_track import Detection, agrees, candidates
from forecast import damped

CENTER = (960., 540.)
SPEED = 720.  # pixels/second on the original 1080p screen
LATENCY = .2693  # v34 median for full + tiles, not a measured gyro latency
RETURN_GAP = .50
MAX_COAST = .38


def move(point, goal, dt, speed=SPEED):
    if dt <= 0:
        return point
    length = dist(point, goal)
    if length <= speed*dt:
        return tuple(goal)
    return tuple(x+(y-x)*speed*dt/length for x, y in zip(point, goal))


def nearest(items):
    return min(items, key=lambda d: (dist(CENTER, d.center), -d.score, d.box), default=None)


def patch(image, item):
    x, y, u, v = item.box
    size = max(6, round((u-x)*.42)), max(8, round((v-y)*.42))
    return cv.getRectSubPix(image, size, tuple(t/2 for t in item.center))


def match(image, previous, template, velocity, *, audit=None, floor=.55, margin=.035, wide=False):
    """Forward-only local template search, validated against a fixed measurement."""
    def reject(reason):
        if audit is not None:
            audit["stop"] = reason
        return None

    h, w = template.shape
    if template.std() < 10:
        return reject("contrast")
    radius = max(10, min(28, h//2))
    if wide:
        radius = max(radius, min(32, max(18, h)))
    cx, cy = ((x+dx)/2 for x, dx in zip(previous.center, velocity))
    area = cv.getRectSubPix(image, (w+2*radius, h+2*radius), (cx, cy))
    scores = cv.matchTemplate(area, template, cv.TM_CCOEFF_NORMED)
    _, peak, _, (i, j) = cv.minMaxLoc(scores)
    if audit is not None:
        audit["peak"] = peak
    if peak < floor:
        return reject("correlation")
    cv.circle(scores, (i, j), max(3, min(w, h)//4), -1, -1)
    if peak-scores.max() < margin:
        return reject("ambiguous")
    dx, dy = velocity[0]+2*(i-radius), velocity[1]+2*(j-radius)
    if hypot(dx, dy) > max(45, min(112, previous.height)):
        return reject("motion")
    x, y, u, v = previous.box
    if not (0 <= x+dx < u+dx <= 1920 and 0 <= y+dy < v+dy <= 1080):
        return reject("edge")
    return Detection((x+dx, y+dy, u+dx, v+dy), None)


class Target:
    """At acquisition use centre distance. Keep an existing visual lock through competition."""

    def __init__(self):
        self.number = 0
        self.last = self.previous_time = self.measured = None
        self.item = self.template = None
        self.velocity = (0., 0.)
        self.history = deque(maxlen=9)

    def needs_frame(self):
        return self.item is not None

    def project(self, image, stamp, fresh):
        return match(image, self.item, self.template, self.velocity, audit=self.audit)

    def update(self, image, stamp, detections):
        fresh = candidates(detections, .15)
        old = self.item
        projected = None
        self.audit = {}
        if old is not None:
            if not 0 < stamp-self.previous_time <= .05:
                self.audit["stop"] = "gap"
            elif stamp-self.measured > MAX_COAST:
                self.audit["stop"] = "timeout"
            else:
                projected = self.project(image, stamp, fresh)
        self.previous_time = stamp
        consistent = [] if projected is None else [d for d in fresh if agrees(projected, d)]
        event, item = "idle", projected
        if projected is not None:
            # Renew an ID only on an unambiguous match. Do not snap across a crossing.
            if len(consistent) == 1:
                event, item = "measure", consistent[0]
            else:
                event = "track"
            self.velocity = tuple(.5*v+.5*(b-a) for v, a, b in zip(self.velocity, old.center, item.center))
        else:
            self.velocity = (0., 0.)
            self.history.clear()
            item = nearest(fresh)
            if item is not None:
                event = ("acquire" if not self.number else "switch"
                         if self.last is not None and stamp-self.last <= RETURN_GAP else "reacquire")
                self.number += 1
            elif old:
                event = "lost"
        self.item = item
        if item is None:
            self.template = None
            return None, None, event, None
        if item.score is not None:
            self.template, self.measured = patch(image, item), stamp
        self.last = stamp
        self.history.append((stamp, *item.center))
        forecast = damped(self.history, .1) if len(self.history) >= 5 else None
        return self.number, item, event, forecast


def cursor(rows, delay, *, predict=False):
    """A delayed view of the forward-only stream. Input frames are in presentation order."""
    index = -1
    point = CENTER
    last = rows[0]["pts"]
    for r in rows:
        now = r["pts"]
        while index+1 < len(rows) and rows[index+1]["pts"] + delay <= now:
            index += 1
        chosen = rows[index] if index >= 0 else None
        goal, identity = CENTER, None
        if chosen is not None and chosen["id"] is not None:
            goal = (chosen["forecast"] if predict and chosen["forecast"] else chosen["center"])
            identity = chosen["id"]
        point = move(point, goal, now-last)
        last = now
        yield point, identity
