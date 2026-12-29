"""Causal camera and target motion for ordinary v22 replay forecasts."""
from collections import Counter, deque
from dataclasses import dataclass, replace
from math import dist, isfinite

import cv2 as cv
import numpy as np

from enemy_crop import _backtrack
from enemy_motion import _background
from enemy_track import Detection
from forecast_check import ForecastCheck, HORIZON, WARNING_PX


PAN_COLUMNS = ("id","mode","flow_frames","background_frames","direction_ratio",
               "v22_x","v22_y","v23_x","v23_y","correction_px")
_RATE = 60.  # velocities below are in screen pixels per nominal 1/60 s
_STEPS = HORIZON*_RATE
_LIMIT = 36.  # maximum change in the 1080p prediction, not a speed limit


@dataclass(frozen=True)
class _Step:
    velocity: tuple
    optical: bool
    background: tuple | None
    measured: bool


def _observe(previous,image,old,current,dt):
    """One interval of target texture and local scenery, normalized by PTS."""
    elapsed = _RATE*dt
    origin = Detection(old.box,old.score)
    speed = tuple((b-a)/elapsed for a,b in zip(old.center,current.center))
    measured = not old.gap and not current.gap
    boxes = _Step(speed,False,None,measured)
    # The same D4 template + forward/backward checks can follow a chip
    # forward in time. The measured center validates it, not its velocity.
    try:
        match = _backtrack(previous,image,origin,[])
    except cv.error:
        return boxes
    if match is None or not match[0]>=.65:
        return boxes
    point = Detection(match[-1],None).center
    if not dist(point,current.center)<=.25*(current.box[3]-current.box[1]):
        return boxes
    velocity = tuple((b-a)/elapsed for a,b in zip(origin.center,point))
    try:
        fit = _background(previous,image,*origin.center,origin.height)
    except cv.error:
        fit = None
    bg = None
    if fit is not None and np.isfinite(fit[0]).all():
        bg = tuple(float(a)/elapsed for a in fit[0])
    return _Step(velocity,True,bg,measured)


def _sweep(steps):
    """Very fast motion may leave the template search area. Require four
    measured intervals in the same direction before extending the lead."""
    if not all(s.measured for s in steps):
        return None
    velocities = np.array([s.velocity for s in steps])
    direction = velocities.mean(axis=0)
    direction /= max(.001,np.linalg.norm(direction))
    along = velocities@direction
    cross = velocities[:,0]*direction[1]-velocities[:,1]*direction[0]
    if (min(along)<=20 or along[-1]<.8*along[:2].mean()
            or np.median(np.abs(cross))>=.3*min(along)):
        return None
    return _STEPS*(11/12)*np.average(velocities,axis=0,weights=(1,2,4,5))


def _lead(steps):
    """Distinguish a reversing camera from a sustained pan, in screen space."""
    last,prior = steps[-1],steps[-2]
    if not last.optical:
        sweep = _sweep(steps)
        return ("sweep" if sweep is not None else "weak"),sweep,None

    speed = np.asarray(last.velocity)
    if prior.optical:
        speed = .85*speed+.15*np.asarray(prior.velocity)
    optical = _STEPS*.75*speed
    if prior.background is None or last.background is None:
        return "flow",optical,None
    bg = np.array([s.background for s in steps if s.background is not None])
    residual = np.array([s.velocity for s in (prior,last)])-bg[-2:]
    if np.linalg.norm(residual[1]-residual[0])>4:
        return "flow",optical,None

    # Compare normalized velocities. A stationary background has no reversal.
    # Weight the newest interval without extending a one-frame reversal.
    total = np.linalg.norm(bg,axis=1).sum()
    ratio = np.linalg.norm(bg.sum(axis=0))/max(.01,total) if total else 1.
    relative = .65*residual[-1]+.35*residual[-2]
    latest = bg[-1]
    change = latest-bg[:-1].mean(axis=0)
    if len(bg)>=3 and ratio<.65 and np.linalg.norm(latest)<6:
        mode,weight = "shake",.75
        pan = .5*latest+.5*bg.mean(axis=0)
    elif ratio>=.65 and np.linalg.norm(latest)>4 and np.linalg.norm(change)>1:
        mode,weight = "trend",5/6
        pan = latest+np.clip(.25*change,-3,3)
    else:
        mode,weight = "steady",.75
        pan = .8*latest+.2*bg[-2]
    return mode,_STEPS*weight*(pan+relative),float(ratio)


def _correct(row,steps):
    original = row.prediction
    if len(steps)<4:
        return "short",original,None
    mode,lead,ratio = _lead(steps)
    if lead is None:
        return mode,original,ratio
    delta = np.asarray(row.center)+lead-original
    length = np.linalg.norm(delta)
    if not isfinite(length):
        return "bounds",original,ratio
    if length>_LIMIT:
        delta *= _LIMIT/length
    point = tuple(float(v) for v in np.asarray(original)+delta)
    if not (0<=point[0]<1920 and 0<=point[1]<1080):
        return "bounds",original,ratio
    return mode,point,ratio


class _History:
    def __init__(self):
        self.last = None
        self.steps = deque(maxlen=4)
        self.check = ForecastCheck()


class PanForecast:
    """Observe positive IDs only. Never feed the forecast back into association."""
    def __init__(self):
        self.last = None
        self.active = {}
        self.modes = Counter()
        self.changed = 0

    def summary(self):
        return dict(forecasts=sum(self.modes.values()),adjusted=self.changed,modes=dict(self.modes))

    def update(self,index,t,previous,image,rows,*,duplicate=False):
        dt = t-self.last[1] if self.last else 0.
        if (self.last is None or previous is None or duplicate or index!=self.last[0]+1
                or not .009<=dt<=.026):
            self.active.clear()
        self.last = index,t
        if duplicate:
            return rows,[]
        active,result,audit = {},[],[]
        for row in rows:
            if row.id<=0 or row.grid_checked:
                result.append(row)
                continue
            track = self.active.get(row.id) or _History()
            if track.last is not None:
                track.steps.append(_observe(previous,image,track.last,row,dt))
            track.last = row
            active[row.id] = track
            if row.prediction is not None:
                mode,point,ratio = _correct(row,track.steps)
                delta = dist(point,row.prediction)
                self.modes[mode] += 1
                audit.append((row.id,mode,sum(s.optical for s in track.steps),
                              sum(s.background is not None for s in track.steps),ratio,
                              *row.prediction,*point,delta))
                if delta:
                    self.changed += 1
                    row = replace(row,prediction=point,
                                  caution=row.caution or delta>WARNING_PX or mode=="sweep")
            # Keep existing warnings and also check the corrected forecasts.
            if track.check.update(t,row.center,row.prediction):
                row = replace(row,caution=True)
            result.append(row)
        self.active = active
        return result,audit
