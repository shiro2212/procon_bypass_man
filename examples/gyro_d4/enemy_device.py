"""Conservative shape veto for a capped, rotating ink dispenser in a replay.

This is a veto on the outputs of the existing v14 tracker. Never feed a
missing result back into its short-term image bridge as a new dropout.
"""
from collections import deque
from math import dist

import cv2 as cv
import numpy as np


def _templates():
    # Synthetic intensity profile: elliptical shade, light slot and thin stem.
    # No saved game pixels, team colors, scene locations or frame numbers.
    y,x = np.ogrid[-10:19,-14:15]
    shade = (x/11)**2+(y/6)**2<=1
    stem = (abs(x)<=2)&(y>=3)
    slot = ((x+1)/3.5)**2+((y-4)/2)**2<=1
    shape = np.full((29,29),100,np.float32)
    shape[17:] = 77
    shape[shade|stem] = 15
    shape[slot] = 135
    shape = cv.GaussianBlur(shape,(3,3),.75)
    for angle in (-18,0,18):
        rotation = cv.getRotationMatrix2D((14.,10.),angle,1.)
        rotated = cv.warpAffine(shape,rotation,(29,29),borderMode=cv.BORDER_REPLICATE)
        for scale in (.83,1.,1.22):
            yield scale,cv.resize(rotated,None,fx=scale,fy=scale)


_BANK = tuple(_templates())


def signature(image,box):
    """Return evidence in box-relative coordinates or None on weak contrast."""
    x,y,u,v = box
    h = v-y
    cx,cy = (x+u)/2,(y+v)/2
    if not (31<=h<=180 and .32*h<=u-x<=1.45*h):
        return None
    radius = round(.72*h)
    if min(cx,cy,image.shape[1]-cx,image.shape[0]-cy)<radius:
        return None
    patch = cv.getRectSubPix(image,(2*radius,2*radius),(cx,cy))
    gray = cv.cvtColor(cv.resize(patch,(86,86)),cv.COLOR_BGR2GRAY).astype(np.float32)
    best = None
    for scale,template in _BANK:
        # Check the upper part of the box and require the neck to be inside it.
        dx,dy = round(14*scale),round(10*scale)
        left,top = 31-dx,15-dy
        scores = cv.matchTemplate(gray[:60],template,cv.TM_CCOEFF_NORMED)
        _,score,_,(i,j) = cv.minMaxLoc(scores[top:43-dy,left:56-dx])
        if score<.60 or (best and best[0]>=score):
            continue
        px,py = i+31,j+15
        head = gray[py-3:py+2,px-6:px+7]
        surround = gray[py-12:py-7,px-7:px+8]
        if head.mean()>94 or surround.mean()-head.mean()<22:
            continue
        best = score,(px,py),scale
    return best


def consistent(first,second):
    if first is None or second is None:
        return False
    a,p,s = first
    b,q,t = second
    return max(a,b)>=.62 and dist(p,q)<=16 and abs(s-t)<=.25


class DeviceFilter:
    """Require two consistent YOLO appearances in three consecutive frames.

    Once rejected, suppress the remainder of that contiguous ID so that
    uncovered glimpses cannot emit stale predictions from the rejected track.
    """
    def __init__(self):
        self.history = {}
        self.blocked = set()

    def update(self,image,rows):
        kept,rejected = [],[]
        active = {}
        for row in rows:
            history = self.history.get(row.id,deque(maxlen=2))
            if row.id not in self.blocked:
                hit = None if row.gap else signature(image,row.box)
                if any(consistent(old,hit) for old in history):
                    self.blocked.add(row.id)
                history.append(hit)
            active[row.id] = history
            if row.id in self.blocked:
                rejected.append(row)
            else:
                kept.append(row)
        self.history = active
        self.blocked.intersection_update(active)
        return kept,rejected
