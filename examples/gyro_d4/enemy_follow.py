"""Causal short D4 tracks for the adaptive tile detections in file replays."""
from collections import deque
from dataclasses import replace
from math import dist

import cv2 as cv

from enemy_bridge import MAX_GAP, _correlation, _patch
from enemy_crop import _backtrack
from enemy_device import signature
from enemy_grid import _colors
from enemy_marker import teammate
from enemy_track import Detection, Observation, agrees, iou, near
from enemy_weak import _teams
from forecast import WINDOW
from forecast_check import ForecastCheck, HORIZON


FOLLOW_COLUMNS = ("id","measurement_id","stage","gap","measurements","history",
                  "correlation","anchor","overlap","forecast")


def _chip(image,d):
    x,y,u,v = d.box
    return _patch(image,*d.center,round(.84*(u-x)),round(.84*d.height))


def _history(stamp,item,image,past):
    """Warm the velocity estimate with pixels only. Never backfill earlier rows."""
    path = deque([(stamp,*item.center)],maxlen=WINDOW)
    for t,frame in reversed(past):
        if not _teams(frame):
            break
        result = _backtrack(image,frame,item,[])
        if not result or result[0]<.72:
            break
        item = Detection(result[-1],None)
        path.appendleft((t,*item.center))
        image = frame
    return path


def _forecast(path):
    """Extrapolate the last two optical steps in screen pixels using actual PTS."""
    if len(path)<5:
        return None
    t,x,y = path[-1]
    start,u,v = path[-3]
    if not .018<=t-start<=.052 or dist((x,y),(u,v))/(t-start)>1920:
        return None
    scale = HORIZON/(t-start)
    px,py = x+scale*(x-u),y+scale*(y-v)
    # Avoid projections into the upper HUD or the player's lower strip.
    if 0<=px<1920 and 120<=py<830:
        return px,py
    return None


class _Run:
    def __init__(self,row,t,image,past):
        self.identity = row.id
        self.last = Detection(row.box,row.score)
        self.anchor = _chip(image,self.last)
        self.measured = t
        self.path = _history(t,self.last,image,past)
        self.check = ForecastCheck()
        self.hits = 1
        self.gap = 0
        self.trail = deque([row.center],maxlen=WINDOW)
        for stamp,x,y in self.path:
            self.check.update(stamp,(x,y),None)

    def step(self,previous,image):
        # Use the same template and forward/backward feature checks in
        # chronological order. The fixed appearance is reset only by YOLO.
        result = _backtrack(previous,image,self.last,[])
        if not result or result[0]<.72 or self.anchor is None:
            return None
        d = Detection(result[-1],None)
        x,y,u,v = d.box
        if not (4<x<u<1916 and 140<y<v<790 and 26<=d.height<=100):
            return None
        patch = _chip(image,d)
        if patch is None:
            return None
        anchor = _correlation(cv.resize(self.anchor,patch.shape[1::-1]),patch)
        if anchor<.65:
            return None
        return d,result[0],anchor

    def fill(self,t,image,teams,step):
        d,corr,anchor = step
        if (self.gap>=MAX_GAP or t-self.measured>.055 or corr<.78 or anchor<.70
                or teammate(image,d.box) or signature(image,d.box) is not None):
            return False
        if self.hits==1 and (self.gap>=2 or anchor<.75):
            return False
        enemy,own,white,area,dark,bright = _colors(image,d,teams)
        return (enemy>=.06 and own<=.32 and white<.22 and area<.09
                and dark<.28 and .10<bright<.90)

    def accept(self,t,image,step,row):
        estimate,corr,anchor = step
        item = Detection(row.box,row.score) if row else estimate
        overlap = iou(estimate.box,item.box) if row else None
        # Translate the short optical path to the latest measured center.
        # A change in YOLO box geometry must not become a velocity spike.
        if row:
            dx,dy = (a-b for a,b in zip(item.center,estimate.center))
            self.path = deque(((s,x+dx,y+dy) for s,x,y in self.path),maxlen=WINDOW)
            self.hits += 1
            self.measured = t
            self.gap = 0
            self.anchor = _chip(image,item)
        else:
            self.gap += 1
        self.last = item
        self.path.append((t,*item.center))
        self.trail.append(item.center)
        prediction = _forecast(self.path) if row else None
        caution = self.check.update(t,item.center,prediction)
        result = Observation(self.identity,item.box,item.score,item.center,True,prediction,
                             caution,tuple(self.trail),gap=self.gap,grid_checked=True,grid_followed=True)
        return result,self.audit(row,corr,anchor,overlap,prediction)

    def audit(self,row,corr=None,anchor=None,overlap=None,prediction=None):
        stage = "flow" if not row else "link" if self.hits>1 else "start"
        return (self.identity,row.id if row else None,stage,self.gap,self.hits,
                len(self.path),corr,anchor,overlap,int(prediction is not None))


class GridFollow:
    """Keep every v20 measurement. Link only isolated one-to-one image matches."""
    def __init__(self):
        self.last = None
        self.past = deque(maxlen=3)
        self.runs = []
        self.starts = self.links = self.fills = self.forecasts = self.rejoins = 0

    def summary(self):
        return dict(starts=self.starts,links=self.links,image_boxes=self.fills,
                    rejoined=self.rejoins,forecasts=self.forecasts)

    def update(self,index,t,previous,image,rows,rejected,*,duplicate=False):
        if (self.last is None or previous is None or duplicate or index!=self.last[0]+1
                or not .009<=t-self.last[1]<=.026):
            self.runs.clear()
            self.past.clear()
        self.last = index,t
        if duplicate:
            return rows,[]
        hits = [row for row in rows if row.grid_checked]
        if not hits and not self.runs:
            self.past.append((t,image))
            return rows,[]
        teams = _teams(image)
        if not teams:
            self.runs.clear()
            self.past.clear()
            return rows,[]

        occupied = [Detection(r.box,r.score) for r in (*rows,*rejected) if not r.grid_checked]
        targets = [Detection(r.box,r.score) for r in hits]
        steps = {run:step for run in self.runs if (step:=run.step(previous,image))}
        matches = {}
        active,extra,audit = [],[],[]
        for run,step in steps.items():
            estimate = step[0]
            if (any(near(estimate,other[0]) for k,other in steps.items() if k is not run)
                    or any(near(estimate,d) for d in occupied)):
                continue
            close = [j for j,d in enumerate(targets) if near(estimate,d)]
            if close:
                j = close[0]
                if (len(close)!=1 or not agrees(estimate,targets[j])
                        or any(near(other[0],targets[j]) for k,other in steps.items()
                               if k is not run)):
                    continue
                if run.gap:
                    self.rejoins += 1
                result,entry = run.accept(t,image,step,hits[j])
                matches[hits[j].id] = result
                self.links += 1
                self.forecasts += int(result.prediction is not None)
            elif run.fill(t,image,teams,step):
                result,entry = run.accept(t,image,step,None)
                extra.append(result)
                self.fills += 1
            else:
                continue
            active.append(run)
            audit.append(entry)
        for row in hits:
            if row.id not in matches:
                run = _Run(row,t,image,self.past)
                matches[row.id] = replace(row,grid_followed=True)
                self.starts += 1
                active.append(run)
                audit.append(run.audit(row))
        self.runs = active
        self.past.append((t,image))
        updated = [matches.get(row.id,row) if row.grid_checked else row for row in rows]
        return updated+extra,audit
