"""Offline matcher for large frontal balloons with tilt or a broken outline."""
from math import dist
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(1,str(Path(__file__).resolve().parents[1]/"gyro_d3"))
from cover import features


def tilted(original):
    """D3 reference at nominal 80px height. Inspect the apex above the fins."""
    if original.shape!=(87,61,4):
        return False
    rows,cols = np.nonzero(original[3:9,:,0]>.25)
    return (len(cols)>=48 and np.ptp(rows)>=4 and np.ptp(cols)<=30
            and 3.2<=abs(float(cols.mean())-30)<=12.)


def _vertex(a,b,c):
    bend = 2*b-a-c
    return float(np.clip(.5*(c-a)/bend,-.5,.5)) if bend>.001 else 0.


def _search(image,anchor,original,height):
    s = height/80
    x,y = anchor
    # A 61 x 87 reference plus a 22px search margin on each edge. The
    # accepted silhouette itself must fit fully in the source frame.
    m = np.array([[s,0,x-52*s],[0,s,y-65*s]])
    tile = cv.warpAffine(image,m,(105,131),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    area = features(tile)
    # A changing backdrop dominates the narrow apex and feet during pans.
    # Use the middle for localization and verify both ends separately.
    scores = cv.matchTemplate(area[8:-8],original[8:-8],cv.TM_CCOEFF_NORMED)
    _,peak,_,(i,j) = cv.minMaxLoc(scores)
    if min(i,j,44-i,44-j)<=0:
        return
    dx = i-22+_vertex(*scores[j,i-1:i+2])
    dy = j-22+_vertex(*scores[j-1:j+2,i])
    center = x+dx*s,y+dy*s
    scores[max(0,j-4):j+5,max(0,i-4):i+5] = -1
    return peak,center,height,float(scores.max()),area[j:j+87,i:i+61],tile[j:j+87,i:i+61]


def locate(image,anchor,original,height,proposal=None):
    """Compare the same identity at neighboring scales without adapting the template."""
    sizes = [round(height*f) for f in (1.,.955,1.045)]
    if proposal is not None and min(abs(proposal-h) for h in sizes)>.01*height:
        sizes.append(proposal)
    choices = [hit for h in sizes
               if (hit:=_search(image,anchor,original,h)) is not None]
    if not choices:
        return
    peak,center,h,second,patch,bgr = max(choices,key=lambda hit:hit[0])
    x,y = center
    # A minor scale change can shift the peak on the same body. Compare
    # in the same four-pixel radius as in the 80px template. Keep the competing peak test
    # within each scale even for large objects.
    if (peak<.55 or dist(center,anchor)>32 or min(x,1919-x)<.38*h
            or min(y,1079-y)<.54*h
            or peak-second<.12 or any(dist(center,p)>max(6.,.05*min(h,h2)) and peak-q<.12
                                     for q,p,h2,*_ in choices)):
        return
    old = original[:,:,0]>.25
    current = patch[:,:,0]>.25
    if (np.sum(old&current)<.60*np.sum(old|current)
            or current[:18,19:42].mean()<.45 or current[70:81,19:42].mean()<.25):
        return
    # The edge of a pale crate can cover the flank while leaving all
    # four bands visible. Reject such views before scoring the center.
    pale = (bgr[12:71,:,1]>146)&(bgr[12:71,:,0]>96)
    if max(pale[:,:10].mean(),pale[:,-10:].mean())>.25:
        return
    for part in (np.s_[6:76,:27],np.s_[6:76,-27:]):
        if cv.matchTemplate(patch[part],original[part],cv.TM_CCOEFF_NORMED)[0,0]<.35:
            return
    return center,h,patch[17:59,16:44]
