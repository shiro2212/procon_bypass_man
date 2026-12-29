"""Causal sliding-window search outside full-frame enemy proposals."""
from collections import deque
from dataclasses import dataclass
from math import dist

import cv2 as cv
import numpy as np

from enemy_crop import _backtrack
from enemy_device import signature
from enemy_marker import teammate
from enemy_track import GRID_FIRST_ID, Detection, Observation, candidates, iou, near
from enemy_weak import _teams, _hue_distance


# Cover the horizontal play area. Adjacent crops overlap by 240 source pixels.
TILES = tuple((336*j,112,576,576) for j in range(5))


def tile_at(index):
    """Visit each column once in five frames, without locking to a 60 Hz second."""
    sweep,j = divmod(index,len(TILES))
    return TILES[(j+2*sweep)%len(TILES)]


def _inside(item,rect):
    x,y,u,v = item.box
    l,t,w,h = rect
    return l+4<x<u<l+w-4 and t+4<y<v<t+h-4


def _small(item):
    x,y,u,v = item.box
    a,b = item.center
    return (y>140 and 32<=item.height<=84 and .33<(u-x)/item.height<1.35
            and dist((a,b),(960,540))>78 and not (abs(a-960)<220 and b>610))


def _colors(image,item,teams):
    x,y,u,v = map(round,item.box)
    patch = image[y:v,x:u]
    hue,sat,value = cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
    colored = (sat>=100)&(value>=76)
    own,enemy = (float(np.mean(colored&(_hue_distance(hue.astype(float),tone)<15)))
                 for tone in teams)
    white = patch.min(axis=2)
    _,_,stats,_ = cv.connectedComponentsWithStats(np.uint8(white>=210))
    area = max(stats[1:,4],default=0)/white.size
    return (enemy,own,float(np.mean(white>206)),float(area),
            float(np.mean(value<75)),float(np.mean(value>175)))


@dataclass(frozen=True)
class _Evidence:
    item: Detection
    rect: tuple
    prior: Detection
    corr: float
    older_corr: float
    overlap: float
    shift: float
    colors: tuple
    estimate: tuple
    age: int


def _accept(e):
    enemy,own,white,area,dark,bright = e.colors
    # Static scenery, a bright ink plume or a large white glyph can also
    # yield a very precise template match. Keep white clothing admissible.
    if (e.shift<1 or dark>=.35 or (dark>=.28 and e.shift<5)
            or not .10<bright<.90 or (enemy>.34 and bright>.62 and white<.03)
            or enemy<.065 or own>.32 or white>.23 or area>=.09
            or (area>.03 and white>.04 and (dark>.15 or e.corr>.92))):
        return False
    if e.item.score>=.05 and max(e.item.score,e.prior.score)>=.085:
        return e.corr>=.76 and e.older_corr>=.70 and e.overlap>=.45
    # A scheduled revisit already has an independent earlier search hit.
    # Demand tighter agreement and both D4 steps for two very weak scores.
    return (e.age>0 and e.corr>=.80 and e.older_corr>=.80 and e.overlap>=.70
            and enemy>=.10 and own<=.20 and white<.15 and dark<=.24)


class GridSearch:
    """Search one new tile per frame. Briefly revisit an uncovered location."""

    def __init__(self):
        self.last = self.focus = self.older = None
        self.history = deque(maxlen=5)
        self.previous_tiles = {}
        self.next_id = GRID_FIRST_ID
        self.frames = self.calls = self.back_checks = self.count = 0

    def summary(self):
        return dict(scan_frames=self.frames,grid_calls=self.calls,prior_calls=self.back_checks,
                    confirmed_boxes=self.count)

    def _scan(self,detector,image,index,rect):
        self.calls += 1
        return candidates(detector.crop(image,rect),.025)

    def _revisits(self,index):
        if self.focus:
            start,point = self.focus
            if index-start<=4:
                return [r for r in TILES if r[0]+24<point[0]<r[0]+r[2]-24]
            self.focus = None
        return []

    def _regions(self,index,image,teams):
        rect = tile_at(index)
        return rect,[rect]+[r for r in self._revisits(index) if r!=rect]

    def _remember(self,index,rect,tiles,open_space):
        fresh = [d for d in tiles[rect] if d.score>=.05 and _inside(d,rect)
                 and _small(d) and open_space(d)]
        if fresh:
            self.focus = index,max(fresh,key=lambda d:d.score).center

    def _in_range(self,item,old_focus):
        return dist(item.center,old_focus[1])<=120

    def _age(self,index,rect,r,item,old_focus):
        return index-old_focus[0] if r!=rect else 0

    def _prior(self,index,previous,detector,rect,old):
        if rect not in self.previous_tiles:
            self.previous_tiles[rect] = self._scan(detector,previous,index-1,rect)
            self.back_checks += 1
        # Several tiles in one frame may see the same player.
        # Only a distinct earlier frame can confirm the candidate.
        prior = candidates([z for rr,zs in self.previous_tiles.items() for z in zs
                            if _inside(z,rr)],.025)
        return [d for d in prior if iou(old.box,d.box)>=.32]

    def _evidence(self,index,image,previous,detector,tiles,occupied,teams):
        rect,active = self._regions(index,image,teams)
        for r in active:
            tiles[r] = self._scan(detector,image,index,r)

        def open_space(item):
            return (not any(near(item,d) for d in occupied)
                    and not any(dist(item.center,d.center)<100
                                for boxes in self.history for d in boxes))

        old_focus = self.focus
        self._remember(index,rect,tiles,open_space)
        if self.older is None:
            return []
        proposed = []
        for r,items in tiles.items():
            for item in items:
                if (item.score<.03 or not _small(item) or not _inside(item,r)
                        or not open_space(item)):
                    continue
                if r!=rect and not self._in_range(item,old_focus):
                    continue
                if (teammate(image,item.box) or signature(image,item.box) is not None):
                    continue
                match = _backtrack(image,previous,item,[])
                if not match or match[0]<.67:
                    continue
                old = Detection(match[-1],None)
                earlier = _backtrack(previous,self.older,old,[])
                if not earlier or earlier[0]<.62:
                    continue
                choices = self._prior(index,previous,detector,r,old)
                if len(choices)!=1:
                    continue
                d = choices[0]
                age = self._age(index,rect,r,item,old_focus)
                proposed.append(_Evidence(item,r,d,match[0],earlier[0],iou(old.box,d.box),
                                          match[2],_colors(image,item,teams),old.box,age))
        return proposed

    _valid = staticmethod(_accept)

    def update(self,index,t,previous,image,detections,kept,rejected,detector,*,duplicate=False):
        if (self.last is None or previous is None or index!=self.last[0]+1 or duplicate
                or not .009<=t-self.last[1]<=.026):
            self.history.clear()
            self.focus = self.older = None
            self.previous_tiles = {}
        self.last = index,t
        if duplicate:
            return kept,[]
        self.history.append(candidates(detections,.025))
        teams = _teams(image)
        if not teams:
            self.history.clear()
            self.focus = self.older = None
            self.previous_tiles = {}
            return kept,[]
        self.frames += 1
        tiles = {}
        occupied = [Detection(r.box,r.score) for r in (*kept,*rejected)]
        evidence = self._evidence(index,image,previous,detector,tiles,occupied,teams)
        self.previous_tiles = tiles
        self.older = previous if len(self.history)>=2 else None
        valid = [e for e in evidence if self._valid(e)]
        best = candidates([e.item for e in valid],.03)
        added,audit = [],[]
        for item in best:
            if any(z!=item and near(item,z) for z in best):
                continue
            e = next(z for z in valid if z.item==item)
            trail = Detection(e.estimate,None).center,item.center
            row = Observation(self.next_id,item.box,item.score,item.center,True,None,
                              False,trail,grid_checked=True)
            self.next_id -= 1
            self.count += 1
            added.append(row)
            audit.append((row.id,*e.rect,e.age,item.score,e.prior.score,e.overlap,
                          e.corr,e.older_corr,e.shift))
        return [*kept,*added],audit
