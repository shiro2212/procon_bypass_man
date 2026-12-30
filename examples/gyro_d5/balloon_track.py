"""One optional YOLO initialization for a rejected Shift-click. Replay only."""
from math import dist, isfinite
from time import monotonic, perf_counter

import live  # Sets up D4's imports. Only the simulated link is constructed.
from appearance import _components
from balloon_color import purple_at
from follow import Seed, observe
from near_pose import extent
from outline import _center
from practice import Practice, verify_clipped, verify_slim, verify_torso
from preview_track import MAX_CLICK, Preview


def unique_box(boxes, point):
    """Post-NMS boxes in native cx, cy, width, height, confidence coordinates."""
    choice = None
    try:
        for box in boxes:
            x,y,w,h,score = map(float,box)
            if (not all(map(isfinite,(x,y,w,h,score))) or not 0<score<=1
                    or not (0<w and 0<h and w/2<=x<=1920-w/2 and h/2<=y<=1080-h/2)):
                return None
            if abs(x-point[0])<=w/2 and abs(y-point[1])<=h/2:
                # Check ambiguity before filtering by size or center distance.
                if choice is not None:
                    return None
                choice = x,y,w,h,score
    except (TypeError,ValueError,OverflowError):
        return None
    if choice is None:
        return None
    x,y,w,h,_ = choice
    if (60<=h<=330 and .35*h<=w<=1.12*h and dist(point,(x,y))<=min(36,.28*h)
            and 640<=x<=1280 and 160<=y<=920):
        return choice


def _slim(image,center,height):
    # D4 has already found exactly one outline with at least 25% yellow.
    # For sparse bodies independently remeasure both ends and require all
    # four dark gaps in the original D5 pixels, even during tracking.
    ends = extent(image,center,height)
    return (60<=height<120 and ends is not None and abs(ends[1]-height)<=.05*height
            and dist(ends[0],center)<=.05*height and Practice.yellow(image,center,height))


def _seed(image,point,box):
    # A model box alone never supplies a position or replaces a missing tip.
    bodies = list(_components(image,point,None,coarse=True,torso=True))
    if len(bodies)!=1:
        return None
    body = bodies[0]
    (cx,cy),h,labels,k,left = body
    x,y,w,full,_ = box
    axis = _center(body)
    if (axis is None or abs(h-full)>.10*h or abs(labels.shape[1]-w)>.15*h
            or dist((x,y),axis)>.10*h):
        return None
    center = tuple(map(round,axis))
    if not (640<=center[0]<=1280 and 160<=center[1]<=920
            and Practice.yellow(image,center,h)):
        return None
    row,col = round(point[1]-cy+h/2),round(point[0]-left)
    if not (0<=row<h and 0<=col<labels.shape[1]):
        return None
    # Keep D4's two-flank support even when the click lands on a stripe.
    r = round(.05*h)
    band = labels[max(0,row-r):row+r+1]==k
    if (band[:,:col+1].any(axis=1)&band[:,col:].any(axis=1)).sum()<r:
        return None
    if (dist(point,center)>min(18,.18*h) or abs(point[0]-cx)>.20*h
            or abs(point[1]-cy)>.25*h):
        if not verify_torso(image,point,center,h,labels,k,row,col):
            return None
    return Seed(*center,h)


class _Preview(Preview):
    def __init__(self,pool,detector,clock):
        super().__init__(clock,match_pool=pool,allow_purple=False,verify_clipped=verify_clipped,
                         verify_slim=verify_slim,torso_check=verify_torso)
        self.detector = detector
        self.proposal = None
        self.used_yolo = False

    def feed(self,frame,click=None):
        if click is None:
            return super().feed(frame)
        # Preview._stop discards history. Save references only, never copies
        # or additional frames. The base path checks continuity and freshness.
        pending = [f for f in self.history if f.index>=click.index]+[frame]
        start = perf_counter()
        base = super().feed(frame,click)
        if base.status!="REJECTED":
            return base
        first = pending[0]
        if (first.index!=click.index or first.received is None or frame.received is None
                or not 0<=self.clock()-first.received<=MAX_CLICK
                or not 0<=self.clock()-frame.received<=.035):
            return self._stop(frame,"STALE")
        point = click.point
        if not (640<=point[0]<=1280 and 160<=point[1]<=920) or purple_at(first.image,point):
            return base
        self.proposal = unique_box(self.detector(first.image,point),point)
        if not 0<=self.clock()-frame.received<=.035:
            return self._stop(frame,"STALE")
        if self.proposal is None:
            return base
        seed = _seed(first.image,point,self.proposal)
        if seed is None:
            return base
        self.clear()
        self.snapped = True
        self.rows = observe(iter(self.inbox.popleft,None),first.index,seed,
                            match_pool=self.match_pool,verify_clipped=verify_clipped,
                            verify_slim=_slim)
        try:
            for sample in pending:
                view = self._advance(sample,start)
                if not self.tracking:
                    return self._stop(frame,view.status,view.reason)
                if not 0<=self.clock()-frame.received<=.035:
                    return self._stop(frame,"STALE")
        except ValueError:
            return self._stop(frame,base.status,base.reason)
        self.status = "TRACKING"
        self.used_yolo = True
        return view


class _Replay(live.Trial):
    def __init__(self,practice,pool,detector,clock):
        super().__init__(practice,live.Simulation(),pool,clock)
        self.preview = _Preview(pool,detector,clock)

    @property
    def proposal(self):
        return self.preview.proposal

    @property
    def used_yolo(self):
        return self.preview.used_yolo

    def step(self,frame,click=None,*,healthy=lambda: True):
        # Keep the result through a STOP for the scorer, until the next click.
        if click is not None:
            self.preview.proposal = None
            self.preview.used_yolo = False
        return super().step(frame,click,healthy=healthy)


def create_trial(practice,pool,detector,*,clock=monotonic):
    """Use D5 motion, pre-hold timestamp and grant checks with no output device."""
    return _Replay(practice,pool,detector,clock)
