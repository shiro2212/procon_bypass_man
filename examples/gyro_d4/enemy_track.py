"""Causal per-enemy tracking in a recorded 1080p game. No capture or output."""
from collections import deque
from dataclasses import dataclass
from math import dist, isfinite, log

from forecast import WINDOW, damped
from forecast_check import ForecastCheck, HORIZON


@dataclass(frozen=True)
class Detection:
    box: tuple
    score: float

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
    score: float
    center: tuple
    confirmed: bool
    prediction: tuple | None
    caution: bool
    trail: tuple
    relative: tuple | None = None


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
                and low<=item.score<=1):
            continue
        valid.append(item)
    kept = []
    for item in sorted(valid,key=lambda d:-d.score):
        if all(iou(item.box,b.box)<.50 and
               dist(item.center,b.center)>.18*min(item.height,b.height) for b in kept):
            kept.append(item)
    return kept


class _Track:
    def __init__(self,identity):
        self.id = identity
        self.path = deque(maxlen=WINDOW)
        self.scores = deque(maxlen=5)
        self.check = ForecastCheck()
        self.last = None
        self.confirmed = False

    def cost(self,item,stamp):
        old = self.last
        x,y = old.center
        u,v = item.center
        h = (old.height+item.height)/2
        ratio = item.height/old.height
        if not .55<=ratio<=1.8 or dist((x,y),(u,v))>min(145,max(45,1.1*h)):
            return None
        if len(self.path)>=2:
            a,b = self.path[-min(4,len(self.path))],self.path[-1]
            factor = (stamp-b[0])/(b[0]-a[0])
            x += (b[1]-a[1])*factor
            y += (b[2]-a[2])*factor
        error = dist((x,y),(u,v))
        if error>max(30,min(95,.57*h)):
            return None
        return error/max(40,h)+.25*abs(log(ratio))+.18*(1-iou(old.box,item.box))

    def measure(self,item,stamp,flow):
        relative = None
        if flow is not None and self.path:
            t,x,y = self.path[-1]
            relative = tuple((b-a-d)/(stamp-t) for a,b,d in zip((x,y),item.center,flow))
        self.path.append((stamp,*item.center))
        self.scores.append(item.score)
        self.last = item
        if len(self.path)>=3 and sum(v>=.08 for v in self.scores)>=2:
            self.confirmed = True
        prediction = None
        if self.confirmed and len(self.path)>=5:
            prediction = damped(self.path,HORIZON)
        caution = self.check.update(stamp,item.center,prediction)
        return Observation(self.id,item.box,item.score,item.center,self.confirmed,prediction,
                           caution,tuple((x,y) for t,x,y in self.path),relative)


def _unique(choices):
    """Reject both sides of a near tie rather than guessing through a crossing."""
    if not choices:
        return None
    options = sorted(choices)
    if len(options)>1 and options[1][0]-options[0][0]<.12:
        return None
    return options[0][1]


class Tracker:
    """Match only consecutive measured frames. An ID is never recycled."""

    def __init__(self,*,start=.15,low=.05):
        if not 0<low<=start<=1:
            raise ValueError("検出スコアの下限を確認してください。")
        self.start,self.low = start,low
        self.tracks = []
        self.next_id = 1
        self.previous = None
        self.vetoed = 0

    def update(self,index,stamp,detections,*,duplicate=False,background=None,teammate=None):
        """Optional background(previous_x,previous_y,height) returns D4 flow."""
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
        if teammate is not None:
            kept = [item for item in boxes if not teammate(item.box)]
            self.vetoed += len(boxes)-len(kept)
            boxes = kept
        costs = [[track.cost(item,stamp) for item in boxes] for track in self.tracks]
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
        self.tracks = active
        return sorted(observations,key=lambda r:r.id)
