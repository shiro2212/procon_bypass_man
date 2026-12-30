"""Single-click scratch storage and parallel exact checks. Simulation only."""
from time import monotonic

import cv2 as cv
import numpy as np

import balloon_lock
from appearance import click_work
from shelf import Shelf


def _candidates(image,x,y,h,*,wide=False):
    bottom = 2.05 if wide else 1.72
    if not 60<=h<=130 or y+bottom*h>=1080:
        return
    radius = min(8*h,700) if wide else min(4.5*h,395)
    left,top = max(0,round(x-radius)),round(y+.5*h)
    crop = image[top:round(y+bottom*h),left:round(x+radius)]
    scale = 100/h
    gray = cv.cvtColor(cv.resize(crop,None,fx=scale,fy=scale),cv.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    # Match exactly the surviving interior of the old zero-padded score
    # map. Shifts up to 19 horizontally and 22 vertically never wrap.
    end = 112 if wide else 82
    rows = slice(25,end)
    finish = gray.shape[1]-32
    cols = slice(32,finish)
    for w in (4,7):
        col = cv.blur(g,(2*w+1,28))
        base = cv.blur(g,(2*w+1,10))
        delta = 2*w+5
        flank = cv.min(col[rows,32-delta:finish-delta],col[rows,32+delta:finish+delta])
        below = base[47:end+22,cols]
        foot = base[34:end+9,cols]
        body = col[rows,cols]
        side = cv.subtract(flank,body)
        bottom_delta = cv.subtract(below,foot)
        score = cv.add(side,cv.min(cv.subtract(below,body),bottom_delta))
        score[(body>=37)|(below<31)|(bottom_delta<10)|(side<6)] = 0
        for _ in range(5):
            _,peak,_,(u,v) = cv.minMaxLoc(score)
            if peak<26:
                break
            score[:,max(0,u-32):u+33] = 0
            i,j = u+32,v+25
            line = gray[:j-5,max(0,i-80):i+81]
            if line.shape[1]<95 or (line<36).mean(axis=1).max()<.8:
                continue
            yield peak,round(left+i/scale),round(top+(j+14)/scale)


class _Click:
    def __init__(self,image):
        self.image = image
        self.labels = {}

    @staticmethod
    def shelf(image,seed):
        return Shelf(image,seed,candidates=_candidates)


class _Replay(balloon_lock._Replay):
    def step(self,frame,click=None,*,healthy=lambda: True):
        if click is None:
            return super().step(frame,healthy=healthy)
        # A delayed click refers to the displayed image. If that image is
        # missing, the original controller must reject the click as usual.
        selected = frame if frame.index==click[0] else next(
            (f for f in self.preview.history if f.index==click[0]),None)
        if selected is None:
            return super().step(frame,click,healthy=healthy)
        token = click_work.set(_Click(selected.image))
        try:
            return super().step(frame,click,healthy=healthy)
        finally:
            click_work.reset(token)


def create_trial(practice,pool,detector,*,clock=monotonic):
    """Use the original age checks, predictions, and simulated decisions."""
    return _Replay(practice,pool,detector,clock)
