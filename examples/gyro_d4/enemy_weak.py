"""Confirm weak YOLO observations in local replays using consecutive D4 matches."""
from dataclasses import dataclass, replace
from math import dist

import cv2 as cv
import numpy as np

from enemy_bridge import Bridge
from enemy_device import signature
from enemy_marker import teammate
from enemy_track import Detection, Observation, candidates, iou, near


def _hue_distance(a,b):
    delta = np.abs(a-b)
    return np.minimum(delta,180-delta)


def _ink(icons):
    """Dominant saturated color in one team's status icons (OpenCV hues)."""
    h,s,v = cv.split(cv.cvtColor(icons,cv.COLOR_BGR2HSV))
    hist = np.bincount(h[(s>125)&(v>105)],minlength=180)
    support = sum(np.roll(hist,i) for i in range(-6,7))
    peak = int(support.argmax())
    if support[peak]<2400:
        return None
    # Mean over the mode, including hues that wrap through red.
    offsets = (np.arange(180)-peak+90)%180-90
    weights = hist*(np.abs(offsets)<=8)
    return (peak+float(np.average(offsets,weights=weights)))%180


def _teams(image):
    own = _ink(image[28:109,570:860])
    other = _ink(image[28:109,1050:1350])
    if own is not None and other is not None and _hue_distance(own,other)>=32:
        return own,other
    return None


def _playfield(d):
    x,y,u,v = d.box
    a,b = d.center
    # The lower center is occupied by the player's own body and weapon.
    return (158<y and v<830 and 40<=v-y<=210 and .38<(u-x)/(v-y)<1.26
            and not (abs(a-960)<215 and b>=594) and dist((a,b),(960,540))>55)


def _appearance(image,box,teams):
    x,y,u,v = map(round,box)
    patch = image[y:v,x:u]
    h,s,value = cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
    # Reject flat ink, shadow, and the white cores of status markers.
    if (not .055<=np.mean(value<73)<=.48 or np.mean(value>176)<.06
            or np.mean(patch.min(axis=2)>206)>.08):
        return False
    saturated = (s>=115)&(value>=82)
    own,enemy = (np.mean(saturated&(_hue_distance(h.astype(float),tone)<14))
                 for tone in teams)
    return enemy>=.18 and own<=1.6*enemy


@dataclass(frozen=True)
class _Path:
    samples: tuple
    overlaps: tuple = ()
    extra_id: int | None = None

    def follows(self,item):
        old = self.samples[-1]
        return (.60<item.height/old.height<1.7
                and dist(old.center,item.center)<min(110,max(42,old.height)))

    def advance(self,item,previous,image):
        # A fresh image match for every step. The proposed center only sets
        # the search window. Bridge checks the peak and forward/backward flow.
        old = self.samples[-1]
        estimate = Bridge().advance(previous,image,old.box,item.center)
        if estimate is None:
            return None
        overlap = iou(estimate,item.box)
        if overlap<.60 or dist(Detection(estimate,None).center,item.center)>.20*item.height:
            return None
        return _Path((*self.samples[-4:],item),(*self.overlaps[-1:],overlap),self.extra_id)

    def supported(self):
        return (len(self.samples)>=3 and min(self.overlaps)>=.65
                and min(d.score for d in self.samples)<.15
                and sum(d.score for d in self.samples[-3:])>=.18)


class WeakStarts:
    """A read-only consumer of v15. No interpolation or feedback to its tracker."""

    def __init__(self):
        self.paths = []
        self.last = None
        self.next_id = -1

    def update(self,index,t,previous,image,detections,kept,rejected,*,duplicate=False):
        if (self.last is None or previous is None or index!=self.last[0]+1
                or not .009<=t-self.last[1]<=.026 or duplicate):
            self.paths.clear()
        self.last = index,t
        if duplicate:
            return kept,[]
        pending = {r.box:r for r in kept if not r.confirmed}
        reserved = [Detection(r.box,r.score) for r in (*kept,*rejected)]
        boxes = candidates(detections,.05)
        possible = []
        teams = None
        for item in boxes:
            if not _playfield(item) or any(near(item,b) for b in boxes if b is not item):
                continue
            owner = pending.get(item.box)
            if any(near(item,b) and not (owner and b.box==item.box) for b in reserved):
                continue
            if teams is None:
                teams = _teams(image)
                if teams is None:
                    break
            if (teammate(image,item.box) or signature(image,item.box) is not None
                    or not _appearance(image,item.box,teams)):
                continue
            possible.append(item)

        paths,added,early = [],[],{}
        for item in possible:
            matches = [p for p in self.paths if p.follows(item)]
            path = None
            if len(matches)==1 and sum(matches[0].follows(b) for b in possible)==1:
                path = matches[0].advance(item,previous,image)
            if path is None:
                path = _Path((item,))
            if not path.supported():
                paths.append(replace(path,extra_id=None))
                continue
            # Never forecast from the weak path. The original tracker alone
            # decides when velocity is reliable enough for a 100 ms forecast.
            trail = tuple(d.center for d in path.samples)
            owner = pending.get(item.box)
            if owner is not None:
                row = replace(owner,confirmed=True,weak=True,trail=trail)
                early[row.id] = row
                path = replace(path,extra_id=None)
            else:
                if path.extra_id is None:
                    path = replace(path,extra_id=self.next_id)
                    self.next_id -= 1
                row = Observation(path.extra_id,item.box,item.score,item.center,True,
                                  None,False,trail,weak=True)
            paths.append(path)
            added.append((row,path))
        self.paths = paths
        rows = [early.get(r.id,r) for r in kept]
        rows.extend(r for r,p in added if r.id<0)
        return rows,added
