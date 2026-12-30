"""One click on a displayed D4 frame. No devices, GUI or control interfaces."""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from time import monotonic, perf_counter
from typing import NamedTuple

import numpy as np

from balloon_color import purple_at, purple_target
from follow import Seed, observe
from forecast import WINDOW, turning
from forecast_check import ForecastCheck
from outline import snap_center


# Live preview budgets, in seconds. Never compare a file PTS to the host clock.
MAX_AGE = .100
MAX_CLICK = .065
PICKABLE = ("READY", "LOST", "REJECTED")


class Click(NamedTuple):
    index: int
    point: tuple
    snap: bool = False


@dataclass(frozen=True)
class Frame:
    index: int
    pts: float
    image: np.ndarray
    received: float | None = None
    drops: int = 0


@dataclass(frozen=True)
class View:
    frame: Frame
    status: str
    center: tuple | None = None
    height: float | None = None
    velocity: tuple | None = None
    prediction: tuple | None = None
    cost_ms: float | None = None
    reason: str = ""
    snapped: bool = False
    caution: bool = False
    flow: tuple | None = None


def stale(frame,now):
    return frame.received is not None and not 0<=now-frame.received<=MAX_AGE


class Preview:
    """Run the unchanged replay iterator one observation at a time.

    A short history ties asynchronous clicks to the pixels the user saw.
    Only consecutive frames of that history can reach the same tracker.
    """
    def __init__(self,clock=monotonic,*,match_pool=None,allow_purple=True,verify_clipped=None,
                 torso_check=None,verify_slim=None):
        self.verify_slim = verify_slim
        self.torso_check = torso_check
        self.verify_clipped = verify_clipped
        self.clock = clock
        self.match_pool = match_pool
        self.allow_purple = allow_purple
        self.previous = None
        self.rows = None
        self.prefetch = None
        self.history = deque(maxlen=5)
        self.inbox = deque()
        self.path = deque(maxlen=WINDOW)
        self.forecast_check = ForecastCheck()
        self.snapped = False
        self.status = "READY"

    @property
    def tracking(self):
        return self.rows is not None

    def clear(self,status="READY"):
        if self.rows is not None:
            self.rows.close()
        self.rows = None
        self.history.clear()
        self.inbox.clear()
        self.path.clear()
        self.forecast_check.clear()
        self.snapped = False
        self.status = status

    def _stop(self,frame,status,reason=""):
        self.clear(status)
        if status in PICKABLE:
            # The just-stopped frame can be selected manually like any
            # other displayed image. It carries no tracker or motion state.
            self.history.append(frame)
        return View(frame,status,reason=reason)

    def _check(self,frame,prev):
        if frame.image.dtype!=np.uint8 or frame.image.shape!=(1080,1920,3):
            raise ValueError("1920×1080のBGRカラー映像が必要です。")
        if not isfinite(frame.pts) or frame.pts<0:
            return "GAP"
        if frame.received is not None:
            if stale(frame,self.clock()) or not 0<=frame.received-frame.pts<=.050:
                return "STALE"
        if prev is not None:
            if (frame.index!=prev.index+1 or frame.drops!=prev.drops
                    or not .009<=frame.pts-prev.pts<=.026
                    or (frame.received is not None and
                        (prev.received is None or frame.received<=prev.received))):
                return "GAP"
            # observe() already checks every tracked pair. Also reject a
            # frozen input before it can serve as the initial click image.
            if (not self.tracking and np.array_equal(prev.image[::64,::64],frame.image[::64,::64])
                    and np.array_equal(prev.image,frame.image)):
                return "FROZEN"

    def _advance(self,sample,start=None):
        self.inbox.append((sample.pts,sample.image))
        if start is None:
            start = perf_counter()
        row = next(self.rows)
        cost = (perf_counter()-start)*1000
        if row.stop or row.center is None:
            status = "FROZEN" if row.stop=="同一画像" else "LOST"
            return self._stop(sample,status,row.stop)
        self.path.append((row.pts,*row.center))
        velocity = None
        if len(self.path)>=2:
            t,x,y = self.path[-min(4,len(self.path))]
            velocity = ((row.center[0]-x)/(row.pts-t),(row.center[1]-y)/(row.pts-t))
        # Both overlays use screen coordinates, including camera movement.
        prediction = turning(self.path,.100,paired_x=True)
        caution = self.forecast_check.update(row.pts,row.center,prediction)
        return View(sample,"TRACKING",row.center,row.height,velocity,prediction,cost,
                    snapped=self.snapped,caution=caution,flow=row.flow)

    def feed(self,frame,click=None):
        """Click(index, (x,y), snap) in source pixels. A pair means exact."""
        failure = self._check(frame,self.previous)
        self.previous = frame
        if failure:
            return self._stop(frame,failure)
        if self.tracking:
            view = self._advance(frame)
        else:
            if self.status not in PICKABLE:
                self.status = "LOST"
            self.history.append(frame)
            if click is None:
                return View(frame,self.status)
            index,point,snap = Click(*click)
            while self.history and self.history[0].index<index:
                self.history.popleft()
            if not self.history or self.history[0].index!=index:
                return self._stop(frame,"STALE")
            first = self.history[0]
            if first.received is not None and not 0<=self.clock()-first.received<=MAX_CLICK:
                return self._stop(frame,"STALE")
            start = perf_counter()
            try:
                transform = purple_target if purple_at(first.image,point) else None
                if transform is not None and not self.allow_purple:
                    raise ValueError("黄色のバルーンを選択してください。")
                if snap:
                    selection = first.image if transform is None else transform(first.image,point)
                    point = snap_center(selection,point,torso_check=self.torso_check)
                    self.snapped = True
                images = iter(self.inbox.popleft,None)
                if self.prefetch is not None and transform is None:
                    self.rows = self.prefetch.take(self.history,point,images)
                if self.rows is None:
                    self.rows = observe(images,first.index,Seed(*point),
                                        match_pool=self.match_pool,target_image=transform,
                                        verify_clipped=self.verify_clipped,verify_slim=self.verify_slim)
                view = self._advance(self.history.popleft(),start)
            except ValueError as exc:
                return self._stop(frame,"REJECTED",str(exc))
            while self.tracking and self.history:
                view = self._advance(self.history.popleft())
            if not self.tracking:
                return self._stop(frame,view.status,view.reason)
            self.status = "TRACKING"
        if stale(frame,self.clock()):
            return self._stop(frame,"STALE")
        return view
