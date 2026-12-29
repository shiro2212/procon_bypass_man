"""Causal, second-resolution verification of weak enemy candidates in replays."""
from collections import deque
from math import dist

import cv2 as cv
import numpy as np

from enemy_device import signature
from enemy_marker import teammate
from enemy_track import Detection, Observation, candidates, iou, near
from enemy_weak import _hue_distance, _teams


def _visible(image,item,teams,*,final):
    """Keep the input gate loose. Check the selected box more strictly."""
    x,y,u,v = item.box
    a,b = item.center
    h = item.height
    if final:
        if not (y>158 and 48<=h<=175 and .36<(u-x)/h<1.25 and dist((a,b),(960,540))>82):
            return False
    elif not (145<b<760 and 32<=h<=182 and .28<(u-x)/h<1.65
              and dist((a,b),(960,540))>45):
        return False
    if abs(a-960)<200 and b>=685:
        return False
    if teammate(image,item.box) or signature(image,item.box) is not None:
        return False
    x,y,u,v = map(round,item.box)
    patch = image[y:v,x:u]
    hue,sat,value = cv.split(cv.cvtColor(patch,cv.COLOR_BGR2HSV))
    colored = (sat>=100)&(value>=76)
    own,enemy = (np.mean(colored&(_hue_distance(hue.astype(float),tone)<15))
                 for tone in teams)
    shadow,bright = np.mean(value<110),np.mean(value>175)
    white = np.mean(patch.min(axis=2)>206)
    if not final:
        return enemy>=.075 and own<2*enemy and shadow>=.015 and bright>=.025 and white<.19
    # Exclude flat ink, dark silhouettes, bright status marks and splash effects.
    return (enemy>=.14 and own<.18 and .035<shadow<.68 and .05<=bright<=.65
            and white<.02 and .01<=np.mean(value<75)<.34)


def _support(history,item):
    """Count distinct recent frames with a nearby, similarly sized proposal."""
    votes = []
    for age,boxes in enumerate(reversed(history),1):
        radius = min(130,max(32,.60*item.height)+15*age)
        scores = [d.score for d in boxes if .53<d.height/item.height<1.85
                  and dist(d.center,item.center)<radius]
        if scores:
            votes.append(max(scores))
    return len(votes),max(votes,default=0.)


def _agrees(primary,second,overlap,peak):
    # Two weak observations require tight agreement. A strong second view
    # can recover a larger extent when the first view covers only the torso.
    return ((overlap>=.80 and min(primary,second)>=.06 and max(primary,second)>=.12)
            or (overlap>=.50 and second>=.20)
            or (overlap>=.35 and second>=.35 and peak>=.15))


class ScaleCheck:
    """Only the secondary pass sees tentative proposals below the v16 floor."""

    def __init__(self):
        self.history = deque(maxlen=5)
        self.previous = None
        self.next_id = -1_000_000_000
        self.calls = self.added = self.early = 0

    def summary(self):
        return dict(secondary_frames=self.calls,confirmed_boxes=self.added,
                    early_boxes=self.early,new_boxes=self.added-self.early)

    def update(self,index,t,image,detections,kept,rejected,detector,*,duplicate=False):
        if (duplicate or self.previous is None or index!=self.previous[0]+1
                or not .009<=t-self.previous[1]<=.026):
            self.history.clear()
        self.previous = index,t
        if duplicate:
            return kept,[]
        boxes = candidates(detections,.025)
        pending = {r.box:r.id for r in kept if not r.confirmed}
        reserved = [Detection(r.box,r.score) for r in (*kept,*rejected)]

        def occupied(item,owner):
            return any(near(item,b) and not (owner in pending and b.box==owner)
                       for b in reserved)

        weak = [d for d in boxes if .05<=d.score<.15 and not occupied(d,d.box)]
        proposals = []
        if weak and len(self.history)>=3:
            teams = _teams(image)
            if teams:
                weak = [d for d in weak if _visible(image,d,teams,final=False)]
                if weak:
                    self.calls += 1
                    other = candidates(detector(image),.025)
                    for d in weak:
                        alt = max(other,key=lambda b:iou(d.box,b.box),default=None)
                        if alt is None:
                            continue
                        overlap = iou(d.box,alt.box)
                        item = alt if alt.score>d.score else d
                        count,peak = _support(self.history,item)
                        if count<3 or peak<.08 or not _agrees(d.score,alt.score,overlap,peak):
                            continue
                        if (occupied(item,d.box)
                                or any(b!=alt and near(item,b) for b in other)
                                or any(b.score>=.05 and near(item,b) and iou(d.box,b.box)<.25
                                       for b in boxes)
                                or not _visible(image,item,teams,final=True)):
                            continue
                        proposals.append((item,d,alt,overlap,count))
        self.history.append(boxes)
        # A shared secondary candidate or overlapping new boxes are ambiguous.
        replacements,new,audit = {},[],[]
        for j,(item,d,alt,overlap,count) in enumerate(proposals):
            if any(j!=k and (alt==p[2] or near(item,p[0])) for k,p in enumerate(proposals)):
                continue
            identity = pending.get(d.box)
            if identity is None:
                identity = self.next_id
                self.next_id -= 1
            # Standalone measurements never create forecasts or mutate v16.
            row = Observation(identity,item.box,item.score,item.center,True,None,False,
                              (item.center,),scale_checked=True)
            if d.box in pending:
                replacements[identity] = row
                self.early += 1
            else:
                new.append(row)
            self.added += 1
            audit.append((identity,d.score,alt.score,overlap,count,
                          "secondary" if item is alt else "primary"))
        return [replacements.get(r.id,r) for r in kept]+new,audit
