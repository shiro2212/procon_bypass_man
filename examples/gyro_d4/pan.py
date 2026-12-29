"""Extra position evidence during rapid camera moves. Never creates a track."""
from math import dist, hypot

import cv2 as cv
import numpy as np


def pan_step(pos,hit,reference,steps):
    """Require direction and step continuity in addition to the reference."""
    if reference is None or hypot(*reference)<20 or len(steps)<3:
        return False
    step = hit[0]-pos[0],hit[1]-pos[1]
    return (hypot(*step)<=60 and dist(step,reference)<=11
            and dist(step,steps[-1])<=18 and np.dot(step,steps[-1])>0)


def near_step(prev,image,pos,height,steps):
    """Check one consecutive pair, only after coherent large-object motion.

    The last observed torso suggests a search position. It cannot replace
    the original template, justify a stale observation or stand in for the
    motion of the background.
    """
    if (len(steps)<3 or hypot(*steps[-1])<16 or hypot(*steps[-2])<8 or
            np.dot(steps[-1],steps[-2])<=0 or dist(steps[-1],steps[-2])>16):
        return None
    step = _body_step(prev,image,pos,height,62,.88,.14)
    if step is None or not 30<=hypot(*step)<=56 or dist(step,steps[-1])>15:
        return None
    return step


def shelf_step(prev,image,pos,height,steps):
    """A rotation may shift the fins without moving the body between frames."""
    if len(steps)<3 or hypot(*steps[-1])<6:
        return None
    step = _body_step(prev,image,pos,height,34,.92,.12)
    if step is None or hypot(*step)>32 or dist(step,steps[-1])>10 or np.dot(step,steps[-1])<=0:
        return None
    return step


def _body_step(prev,image,pos,height,r,minimum,margin):
    x,y = map(round,pos)
    w,h = round(.25*height),round(.38*height)
    if min(x-w,1919-x-w,y-h,1079-y-h)<r:
        return None
    patch = cv.cvtColor(prev[y-h:y+h+1,x-w:x+w+1],cv.COLOR_BGR2GRAY)
    if patch.std()<12:
        return None
    area = cv.cvtColor(image[y-h-r:y+h+r+1,x-w-r:x+w+r+1],cv.COLOR_BGR2GRAY)
    scores = cv.matchTemplate(area,patch,cv.TM_CCOEFF_NORMED)
    _,peak,_,(i,j) = cv.minMaxLoc(scores)
    step = i-r,j-r
    if not peak>=minimum:
        return None
    scores[max(0,j-9):j+10,max(0,i-9):i+10] = -1
    if not peak-scores.max()>=margin:
        return None
    return step
