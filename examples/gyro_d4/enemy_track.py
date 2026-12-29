"""Causal per-enemy tracking in a recorded 1080p game. No capture or output."""
from collections import deque
from dataclasses import dataclass
from math import dist, isfinite, log

from enemy_bridge import Bridge, MAX_GAP
from forecast import WINDOW, damped
from forecast_check import ForecastCheck, HORIZON


GRID_FIRST_ID = -3_000_000_000


@dataclass(frozen=True)
class Detection:
    box: tuple
    score: float | None

    @property
    def center(self):
        x,y,u,v = self.box
        return (x+u)/2,(y+v)/2

    @property
    def height(self):
        return self.box[3]-self.box[1]


@dataclass(frozen=True)
class Observation:
    id: int
    box: tuple
    score: float | None
    center: tuple
    confirmed: bool
    prediction: tuple | None
    caution: bool
    trail: tuple
    relative: tuple | None = None
    gap: int = 0
    weak: bool = False
    scale_checked: bool = False
    crop_checked: bool = False
    grid_checked: bool = False
    grid_followed: bool = False


def iou(a,b):
    x,y,u,v = a
    i,j,k,l = b
    area = max(0,min(u,k)-max(x,i))*max(0,min(v,l)-max(y,j))
    return area/((u-x)*(v-y)+(k-i)*(l-j)-area)


def candidates(detections,low):
    """Discard malformed, tiny or duplicate boxes before associating tracks."""
    valid = []
    for item in detections:
        x,y,u,v = item.box
        if not (0<=x<u<=1920 and 0<=y<v<=1080 and u-x>=8 and v-y>=12
                and item.score is not None and low<=item.score<=1):
            continue
        valid.append(item)
    kept = []
    for item in sorted(valid,key=lambda d:-d.score):
        if all(iou(item.box,b.box)<.50 and
               dist(item.center,b.center)>.18*min(item.height,b.height) for b in kept):
            kept.append(item)
    return kept


def expected(path,stamp):
    """One step from up to four consecutive source timestamps."""
    b = path[-1]
    if len(path)==1:
        return b[1],b[2]
    a = path[-min(4,len(path))]
    factor = (stamp-b[0])/(b[0]-a[0])
    return b[1]+(b[1]-a[1])*factor,b[2]+(b[2]-a[2])*factor


class _Track:
    def __init__(self,identity):
        self.id = identity
        self.path = deque(maxlen=WINDOW)
        self.scores = deque(maxlen=5)
        self.check = ForecastCheck()
        self.last = None
        self.confirmed = False
        self.gap = 0
        self.bridge = None

    def cost(self,item,stamp):
        old = self.last
        x,y = old.center
        u,v = item.center
        h = (old.height+item.height)/2
        ratio = item.height/old.height
        if not .55<=ratio<=1.8 or dist((x,y),(u,v))>min(145,max(45,1.1*h)):
            return None
        error = dist(expected(self.path,stamp),(u,v))
        if error>max(30,min(95,.57*h)):
            return None
        return error/max(40,h)+.25*abs(log(ratio))+.18*(1-iou(old.box,item.box))

    def advance(self,frames,stamp):
        if self.bridge is None:
            self.bridge = Bridge()
        box = self.bridge.advance(*frames,self.last.box,expected(self.path,stamp))
        return Detection(box,None) if box is not None else None

    def can_fill(self,stamp):
        return self.gap<MAX_GAP and stamp-self.path[-1-self.gap][0]<=.055

    def measure(self,item,stamp,flow):
        relative = None
        if flow is not None and self.path:
            t,x,y = self.path[-1]
            relative = tuple((b-a-d)/(stamp-t) for a,b,d in zip((x,y),item.center,flow))
        self.path.append((stamp,*item.center))
        if item.score is None:
            self.gap += 1
        else:
            self.bridge = None
            self.gap = 0
        self.scores.append(item.score or 0.)
        self.last = item
        if len(self.path)>=3 and sum(v>=.08 for v in self.scores)>=2:
            self.confirmed = True
        prediction = None
        if self.confirmed and len(self.path)>=5 and sum(v>0 for v in self.scores)>=3:
            prediction = damped(self.path,HORIZON)
        caution = self.check.update(stamp,item.center,prediction)
        return Observation(self.id,item.box,item.score,item.center,self.confirmed,prediction,
                           caution,tuple((x,y) for t,x,y in self.path),relative,self.gap)


def _unique(choices):
    """Reject both sides of a near tie rather than guessing through a crossing."""
    if not choices:
        return None
    options = sorted(choices)
    if len(options)>1 and options[1][0]-options[0][0]<.12:
        return None
    return options[0][1]


def near(a,b):
    """Never fill over a competing (or explicitly vetoed) detection."""
    return iou(a.box,b.box)>.08 or dist(a.center,b.center)<.52*max(a.height,b.height)


def agrees(estimate,box):
    return (.63<=box.height/estimate.height<=1.58
            and dist(estimate.center,box.center)<=max(11,.32*estimate.height)
            and iou(estimate.box,box.box)>=.24)


class Tracker:
    """Short image-only updates require consecutive frames and prior YOLO support."""

    def __init__(self,*,start=.15,low=.05):
        if not 0<low<=start<=1:
            raise ValueError("検出スコアの下限を確認してください。")
        self.start,self.low = start,low
        self.tracks = []
        self.next_id = 1
        self.previous = None
        self.vetoed = 0

    def update(self,index,stamp,detections,*,duplicate=False,background=None,teammate=None,
               frames=None):
        """Pass (previous,current) BGR frames to enable the D4 image bridge."""
        if not isfinite(stamp) or stamp<0:
            raise ValueError("録画の表示時刻を確認してください。")
        if self.previous:
            i,t = self.previous
            if index!=i+1 or not .009<=stamp-t<=.026:
                self.tracks.clear()
        self.previous = index,stamp
        if duplicate:
            self.tracks.clear()
            return []

        boxes = candidates(detections,self.low)
        all_boxes = boxes
        if teammate is not None:
            kept = [item for item in boxes if not teammate(item.box)]
            self.vetoed += len(boxes)-len(kept)
            boxes = kept
        costs = [[track.cost(item,stamp) for item in boxes] for track in self.tracks]
        estimates = {}
        if frames is not None:
            for i,track in enumerate(self.tracks):
                if not track.confirmed:
                    continue
                missing = all(c is None for c in costs[i])
                if not track.gap and (not missing or max(track.scores)<self.start
                                      or sum(s>0 for s in track.scores)<4):
                    continue
                if missing and not track.can_fill(stamp):
                    continue
                estimate = track.advance(frames,stamp)
                if estimate and not (teammate and teammate(estimate.box)):
                    estimates[i] = estimate
        # Drop both optical hypotheses near one another. Vetoes still count as
        # competing boxes, including on the first frame of reacquisition.
        ambiguous = {i for i,estimate in estimates.items()
                     if any(k!=i and near(estimate,other) for k,other in estimates.items())}
        # An image-only ID must revalidate against the pixels at reacquisition.
        # A continuously detected ID always has first claim on a box.
        for i,track in enumerate(self.tracks):
            if not track.gap:
                continue
            for j,item in enumerate(boxes):
                if costs[i][j] is None:
                    continue
                if (i not in estimates or i in ambiguous or not agrees(estimates[i],item)
                        or any(alt is not item and near(estimates[i],alt) for alt in all_boxes)
                        or any(not other.gap and costs[k][j] is not None
                               for k,other in enumerate(self.tracks))):
                    costs[i][j] = None
        best = [_unique([(cost,j) for j,cost in enumerate(row) if cost is not None])
                for row in costs]
        active,observations = [],[]
        for j,item in enumerate(boxes):
            i = _unique([(row[j],i) for i,row in enumerate(costs) if row[j] is not None])
            flow = None
            if i is not None and best[i]==j:
                track = self.tracks[i]
                # A weak detection can continue a fresh strong track briefly.
                if max(max(track.scores),item.score)<self.start:
                    continue
                if background is not None:
                    flow = background(*track.last.center,track.last.height)
            elif item.score>=self.start:
                track = _Track(self.next_id)
                self.next_id += 1
            else:
                continue
            observations.append(track.measure(item,stamp,flow))
            active.append(track)
        for i,estimate in estimates.items():
            track = self.tracks[i]
            if (track in active or not track.can_fill(stamp) or i in ambiguous
                    or any(near(estimate,item) for item in all_boxes)):
                continue
            observations.append(track.measure(estimate,stamp,None))
            active.append(track)
        self.tracks = active
        return sorted(observations,key=lambda r:r.id)
