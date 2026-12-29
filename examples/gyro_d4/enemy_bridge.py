"""Image evidence for one short YOLO dropout in the offline D4 tracker."""
from math import dist

import cv2 as cv
import numpy as np

from scale_track import SCALE_STEP


MAX_GAP = 3


def _patch(image,x,y,w,h):
    if x<w/2 or x>=1920-w/2 or y<h/2 or y>=1080-h/2:
        return None
    return cv.getRectSubPix(image,(w,h),(float(x),float(y)))


def _correlation(a,b):
    return float(cv.matchTemplate(a,b,cv.TM_CCOEFF_NORMED)[0,0])


def _visible(patch):
    if patch is None:
        return False
    # Avoid following a dark wall or a bright patch of ink. Require some
    # shading in the upper body without assuming either team's ink hue.
    value = patch.max(axis=2)
    upper = value[:round(.65*len(value))]
    return np.mean(value>=48)>=.50 and np.mean(upper<128)>=.08


def _match(reference,current,expected,radius):
    """Find an isolated peak near the predicted point, using the fixed anchor."""
    h,w = reference.shape[:2]
    area = _patch(current,*expected,w+2*radius,h+2*radius)
    if area is None:
        return None
    scores = cv.matchTemplate(area,reference,cv.TM_CCOEFF_NORMED)
    _,peak,_,(u,v) = cv.minMaxLoc(scores)
    if peak<.58 or min(u,v,2*radius-u,2*radius-v)<1:
        return None
    cv.circle(scores,(u,v),max(5,round(.28*min(h,w))),-1,-1)
    if scores.max()>peak-.055:
        return None
    return expected[0]+u-radius,expected[1]+v-radius


def _flow(previous,current,center,peak,width,height):
    """D4 forward/backward flow inside the target rather than the background."""
    w,h = width+40,height+40
    first = _patch(previous,*center,w,h)
    second = _patch(current,*peak,w,h)
    if first is None or second is None:
        return None
    a,b = (cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in (first,second))
    mask = np.zeros_like(a)
    mask[20:-20,20:-20] = 1
    p = cv.goodFeaturesToTrack(a,45,.012,max(3,width/14),mask=mask,blockSize=5)
    if p is None or len(p)<5:
        return None
    options = dict(winSize=(13,13),maxLevel=1,
                   criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,18,.012))
    q,forward,err = cv.calcOpticalFlowPyrLK(a,b,p,None,**options)
    back,reverse,_ = cv.calcOpticalFlowPyrLK(b,a,q,None,**options)
    valid = ((forward[:,0]>0)&(reverse[:,0]>0)&(err[:,0]<24)
             &(np.linalg.norm((back-p)[:,0],axis=1)<1.4))
    delta = (q-p)[:,0]
    minimum = max(5,.36*len(p))
    if valid.sum()<minimum:
        return None
    median = np.median(delta[valid],axis=0)
    keep = valid & (np.linalg.norm(delta-median,axis=1)<max(2.8,.06*height))
    if keep.sum()<minimum:
        return None
    points = p[keep,0]
    spread = np.ptp(points,axis=0)
    if spread[0]<.28*width or spread[1]<.30*height:
        return None
    shift = np.median(delta[keep],axis=0)
    if np.linalg.norm(shift)>max(3,.07*height):
        return None
    # Fit a small isotropic size change only after the local motion agrees.
    offsets = points-points.mean(axis=0)
    change = float(np.sum(offsets*delta[keep])/np.sum(offsets**2))
    if abs(change)>2*SCALE_STEP:
        return None
    return (peak[0]+float(shift[0]),peak[1]+float(shift[1])),1+max(-SCALE_STEP,min(SCALE_STEP,change))


class Bridge:
    """Keep the last measured appearance fixed throughout a single gap."""

    def __init__(self):
        self.reference = None

    def advance(self,previous,image,last_box,expected_xy):
        x,y,u,v = last_box
        center = (x+u)/2,(y+v)/2
        w,h = u-x,v-y
        if (not 16<=w<=300 or not 24<=h<=370 or min(center[1],expected_xy[1])<146
                or dist(center,expected_xy)>min(110,max(42,h))):
            return None
        width,height = round(.78*w),round(.78*h)
        old = _patch(previous,*center,width,height)
        if not _visible(old) or np.max(np.std(old,axis=(0,1)))<14:
            return None
        if self.reference is None:
            self.reference = old
        anchor = cv.resize(self.reference,(width,height))
        radius = max(15,min(46,round(.42*h)))
        peak = _match(anchor,image,expected_xy,radius)
        if peak is None:
            return None
        move = _flow(previous,image,center,peak,width,height)
        if move is None:
            return None
        (a,b),scale = move
        if (b<146 or dist((a,b),center)>min(145,max(45,1.1*h))
                or dist((a,b),expected_xy)>radius):
            return None
        now = _patch(image,a,b,width,height)
        if not _visible(now) or _correlation(old,now)<.59 or _correlation(anchor,now)<.54:
            return None
        dx,dy = w*scale/2,h*scale/2
        if not (0<=a-dx<a+dx<=1920 and 0<=b-dy<b+dy<=1080):
            return None
        return a-dx,b-dy,a+dx,b+dy
