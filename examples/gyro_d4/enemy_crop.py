"""Check small enemies on zoomed-in, source-resolution regions of a replay."""
from collections import deque
from dataclasses import dataclass
from math import dist

import cv2 as cv
import numpy as np

from enemy_bridge import _patch, _flow, _match, _correlation
from enemy_device import signature
from enemy_marker import teammate
from enemy_track import Detection, Observation, candidates, iou, near
from enemy_weak import _teams, _hue_distance


def _eligible(d):
    x,y,u,v = d.box
    a,b = d.center
    return (138<y and v<790 and 29<=d.height<=119 and .30<(u-x)/d.height<1.45
            and not (abs(a-960)<195 and b>=625) and dist((a,b),(960,540))>55)


def _seeds(boxes,history,occupied):
    """One vote per distinct *earlier* frame, never a vote from the seed itself."""
    selected = []
    for age,dets in enumerate([boxes]+list(history)[-1:]):
        for d in dets:
            if not _eligible(d) or any(near(d,r) for r in occupied):
                continue
            if any(dist(n.center,d.center)<95 for _,n,_ in selected):
                continue
            votes = []
            for j,past in enumerate(reversed(history),1):
                if age==j:
                    continue
                close = [n.score for n in past if .48<n.height/d.height<2.1
                         and dist(d.center,n.center)<max(48,1.05*d.height)+14*j]
                if close:
                    votes.append(max(close))
            if len(votes)<2 or max(*votes,d.score)<.04:
                continue
            # Avoid spending an inference (or hiding an older seed) if
            # neither the normal nor the rapid-pan check could pass.
            if not age and (len(votes)<3 or d.score<.04) and max(votes)<.10:
                continue
            selected.append((age,d,votes))
    return selected


def region(seed):
    """A square fully within the original frame, including at the screen edges."""
    w = 640 if seed.height<75 else 768
    x,y = seed.center
    return max(0,min(1920-w,round(x-w/2))),max(0,min(1080-w,round(y-w/2))),w,w


def _backtrack(image,previous,item,past):
    """Match current pixels to the previous frame with D4's template and LK checks."""
    x,y,u,v = item.box
    a,b = item.center
    neighbors = [z for z in past if .48<z.height/item.height<2.1
                 and dist(z.center,item.center)<max(50,1.25*item.height)]
    expected = [item.center]
    if len(neighbors)==1:
        expected.append(neighbors[0].center)
    # With a fast pan or occluded legs, retry the interior of the upper body.
    for upper in (False,True):
        if upper and (item.height<65 or len(neighbors)!=1):
            continue
        w,h = round((u-x)*(.64 if upper else .84)),round((v-y)*(.5 if upper else .84))
        offset = h/2-(v-y)/2 if upper else 0.
        center = a,b+offset
        patch = _patch(image,*center,w,h)
        if patch is None or np.max(np.std(patch,axis=(0,1)))<14:
            continue
        for px,py in expected:
            peak = _match(patch,previous,(px,py+offset),max(24,round(.6*h)))
            if peak is None:
                continue
            flow = _flow(image,previous,center,peak,w,h)
            if flow is None:
                continue
            (mx,my),scale = flow
            old = _patch(previous,mx,my,w,h)
            if old is None:
                continue
            corr = _correlation(patch,old)
            my -= offset
            if dist((mx,my),item.center)>max(52,1.25*item.height):
                continue
            dx,dy = (u-x)*scale/2,(v-y)*scale/2
            estimate = (mx-dx,my-dy,mx+dx,my+dy)
            overlap = max((iou(estimate,d.box) for d in neighbors),default=0.)
            if upper and overlap<.45:
                continue
            return corr,overlap,dist((mx,my),item.center),upper,estimate
    return None

def _appearance(image,item,teams):
    """Reject markers with broad white cores while allowing pale clothing."""
    x,y,u,v = map(round,item.box)
    patch = image[y:v,x:u]
    hue,sat,value = cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
    colored = (sat>=100)&(value>=76)
    own,enemy = (float(np.mean(colored&(_hue_distance(hue.astype(float),tone)<15)))
                 for tone in teams)
    white = patch.min(axis=2)
    bright = float(np.mean(white>206))
    if (own>.32 or np.mean(value<75)>.23 or bright>.27 or not .1<np.mean(value>175)<.90
            or teammate(image,item.box) or signature(image,item.box) is not None):
        return None
    if bright>.02:
        _,_,stats,_ = cv.connectedComponentsWithStats(np.uint8(white>=210))
        for l,t,w,h,area in stats[1:]:
            if w>=.35*(u-x) and area>=.025*white.size:
                # Broad X marks, names and glare. Keep a bright edge beside
                # a character only when the rest of the box is not a glyph.
                edge = t==0 or t+h==v-y or (h>.55*(v-y) and (l==0 or l+w==u-x))
                if w>.72*(u-x) or not edge:
                    return None
    return enemy,own,bright


def _accept(item,age,seed,votes,colors,match):
    enemy,own,white = colors
    corr,old,shift,upper,estimate = match
    overlap = iou(seed.box,item.box)
    peak = max(votes)
    if len(votes)<2 or shift<2.5 or overlap<.35:
        return False
    if upper and shift>.45*item.height:
        # A rapid pan needs an independent prior observation at the D4 position.
        return (not age and old>=.50 and item.score>=.08 and enemy>.18
                and peak>=.10 and corr>=.50)
    if corr<.81:
        return False
    if age:
        return (item.score>=.18 and iou(estimate,seed.box)>=.50 and enemy>.02
                and (enemy>.14 or (white>.04 and own<.16)))
    if enemy<.12 or len(votes)<3 or seed.score<.04:
        return False
    if old<.50 and (overlap<.50 or peak<.15 or seed.score<.06):
        return False
    return item.score>=.07 or (old>=.65 and overlap>=.50 and seed.score>=.05)


@dataclass(frozen=True)
class _Proposal:
    item: Detection
    owner: int | None
    age: int
    region: tuple
    hits: int
    seed: Detection
    match: tuple


class CropCheck:
    """A read-only consumer of the v17 result, using current and past images."""

    def __init__(self):
        self.history = deque(maxlen=4)
        self.last = None
        self.next_id = -2_000_000_000
        self.frames = self.calls = self.count = self.early = self.previous_seeds = 0

    def summary(self):
        return dict(crop_frames=self.frames,crops=self.calls,confirmed_boxes=self.count,
                    early_boxes=self.early,new_boxes=self.count-self.early,
                    previous_seeds=self.previous_seeds)

    def update(self,index,t,previous,image,detections,kept,rejected,detector,*,duplicate=False):
        if (self.last is None or previous is None or index!=self.last[0]+1
                or not .009<=t-self.last[1]<=.026 or duplicate):
            self.history.clear()
        self.last = index,t
        if duplicate:
            return kept,[]
        boxes = candidates(detections,.025)
        occupied = [Detection(r.box,r.score) for r in kept if r.confirmed]
        occupied.extend(Detection(r.box,r.score) for r in rejected)
        pending = [r for r in kept if not r.confirmed]
        seeds = _seeds(boxes,self.history,occupied)
        past = self.history[-1] if self.history else ()
        self.history.append(boxes)
        if not seeds or not (teams:=_teams(image)):
            return kept,[]
        proposed = []
        self.frames += 1
        for age,seed,votes in seeds:
            rect = region(seed)
            self.calls += 1
            found = candidates(detector.crop(image,rect),.025)
            for item in found:
                if (not _eligible(item) or not 36<=item.height<=100 or item.score<.05
                        or dist(item.center,seed.center)>95 or abs(item.center[0]-960)<65
                        or iou(seed.box,item.box)<.35 or any(near(item,z) for z in occupied)
                        or any(z!=item and z.score>=.05 and near(item,z) for z in found)):
                    continue
                owners = [r for r in pending if near(item,Detection(r.box,r.score))]
                if owners and (len(owners)>1 or age or owners[0].box!=seed.box):
                    continue
                colors = _appearance(image,item,teams)
                if colors is None:
                    continue
                match = _backtrack(image,previous,item,past)
                if match is not None and _accept(item,age,seed,votes,colors,match):
                    proposed.append(_Proposal(item,owners[0].id if owners else None,
                                              age,rect,len(votes),seed,match))
        replacements,new,audit = {},[],[]
        for p in proposed:
            if any(z is not p and (near(p.item,z.item)
                   or p.owner is not None and p.owner==z.owner) for z in proposed):
                continue
            identity = p.owner
            if identity is None:
                identity = self.next_id
                self.next_id -= 1
            corr,old,shift,upper,estimate = p.match
            item = p.item
            trail = Detection(estimate,None).center,item.center
            row = Observation(identity,item.box,item.score,item.center,True,None,False,
                              trail,crop_checked=True)
            if p.owner is None:
                new.append(row)
            else:
                replacements[identity] = row
                self.early += 1
            self.count += 1
            self.previous_seeds += p.age
            audit.append((identity,*p.region,p.age,p.hits,p.seed.score,item.score,
                          iou(p.seed.box,item.box),corr,old,shift,int(upper)))
        return [replacements.get(r.id,r) for r in kept]+new,audit
