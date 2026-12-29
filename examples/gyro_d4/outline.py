"""Click-time outline measurement and verification on a moving shelf."""
from math import dist

import cv2 as cv
import numpy as np

from appearance import _components, _small_feet, _stripe_stack
from cover import features
from near_pose import extent
from scale_track import band_span


def proposal_center(image,raw,aligned,*,neighbor=False):
    """Refine one D3 proposal once, before automatic height measurement."""
    x,y = raw.x,raw.y
    ordinary = aligned.x,aligned.y
    ends = extent(image,(x,y),raw.h) if raw.h>=120 else None
    if ends is None:
        return ordinary
    (_,cy),h = ends
    # Keep a consistent flank fit. The D3 vertical correction is at most
    # three pixels, and the fins can bias both flanks in the same direction.
    close = abs(aligned.x-x)<=.04*h
    if close and abs(aligned.y-cy)<=3:
        # A nearby body can bias the flank fit. Where the stripe correction
        # saturates, measure Y and average the two agreeing X estimates.
        if neighbor and cy-y>3:
            return (x+aligned.x)/2,cy
        return ordinary
    bodies = list(_components(image,(x,cy),None))
    if not bodies:
        return ordinary
    if len(bodies)!=1:
        return None
    if cy-y>3:
        # Looking down, the apex can be shifted relative to the base.
        # Correct the height bias without moving toward that tip.
        x = aligned.x if close else x
    else:
        axis = _center(bodies[0])
        if axis is not None and abs(axis[0]-x)<=.10*h:
            x = (axis[0]+x)/2
    return x,cy


def small_axis(image,center,height):
    """Independently verify a small stripe detection against a single outline."""
    bodies = list(_components(image,center,None))
    if len(bodies)!=1 or abs(bodies[0][1]-height)>.10*height:
        return None
    span = band_span(image,center,height,core=True)
    if span is None or not .30*height<=span<=.36*height:
        return None
    return _center(bodies[0])


def initial_height(image,click):
    """Estimate height from the clicked frame alone. Never move the click."""
    if (image.shape!=(1080,1920,3) or image.dtype!=np.uint8
            or not 0<=click[0]<1920 or not 0<=click[1]<1080):
        raise ValueError("選択画像と中心座標を確認してください。")
    candidates = list(_components(image,click,None))
    if len(candidates)!=1:
        raise ValueError("選択対象の輪郭を一つに絞れません。")
    component = candidates[0]
    (_,cy),h,labels,k,_ = component
    offset = click[1]-cy
    mask = labels==k
    if abs(offset)<=.05*h and mask.sum()>=.29*h*h:
        # Small back views can have no visible stripes. Require a tapered
        # crown above a wide base instead of accepting a solid rectangle.
        w = mask.shape[1]
        back = (h<120 and mask[:round(.10*h)].mean()<.5
                and mask[round(.20*h):round(.35*h)].mean()<.8
                and mask[round(.60*h):round(.85*h)].mean()>.8
                and mask[round(.25*h):round(.65*h),round(.3*w):round(.7*w)].mean()>.95)
        if back or _striped(image,component) or band_span(image,click,h,core=True):
            return h,False
    elif h>=120 and abs(offset)<=.03*h:
        # A side view can have less yellow fill. Verify a unique four-bar
        # profile and both endpoints independently before trusting its size.
        side = _stripe_stack(image,click,h)
        span = band_span(image,click,h,core=True)
        ends = extent(image,click,h)
        if (side is not None and dist(click,side[0])<=5 and abs(side[1]-h)<=.05*h
                and span is not None and abs(span*3.05-h)<=.05*h
                and ends is not None and abs(ends[1]-h)<=.05*h):
            return h,False
    elif offset>.05*h:
        # The clicked midpoint and component apex give an inclusive height.
        # Independently require the feet beyond the torso and four native bars.
        half = round(h/2+offset)
        ends = extent(image,click,2*half)
        if ends is not None:
            center,full = ends
            span = band_span(image,click,full,core=True)
            if (90<=full<=330 and .78*full<=h<=.92*full
                    and dist(click,center)<=6 and span is not None
                    and .30*full<=span<=.36*full
                    and (full>=120 or (dist(click,center)<=.03*full
                         and _small_feet(image,center,full,round(cy+h/2))))):
                # A thin tip can disappear in the row-width measurement.
                # Include it only if both size measurements agree.
                inclusive = 2*half+1
                if full<inclusive<=min(330,1.04*full,1.04*3.05*span):
                    full = inclusive
                return full,True
    raise ValueError("選択対象の全高を確認できません。")


def _striped(image,component):
    (x,y),h,labels,k,left = component
    # Count enclosed dark runs on the interior, not stripes on a wall.
    top = round(y-h/2)
    w = labels.shape[1]
    b,g,r = image[top:top+h,int(left):int(left+w)].astype(np.int16).transpose(2,0,1)
    yellow = np.minimum(g,r)-b>25
    bounded = (np.maximum.accumulate(yellow,axis=1)
               & np.maximum.accumulate(yellow[:,::-1],axis=1)[:,::-1])
    interior = (~yellow)&bounded
    strip = interior[round(.14*h):round(.75*h)]
    vote = cv.boxFilter(strip.astype(np.uint8),-1,(5,1),normalize=False)>=3
    ends = np.diff(np.pad(vote,((1,1),(0,0))).astype(np.int8),axis=0)
    columns = np.flatnonzero(np.count_nonzero(ends,axis=0)==8)
    columns = columns[(columns>=3)&(columns<w-3)]
    if len(columns)<4:
        return False
    runs = np.nonzero(ends[:,columns].T)[1].reshape(-1,4,2)
    period = np.diff(runs.mean(axis=2),axis=1)/h
    good = np.all(abs(period-.117)<.055,axis=1)
    good &= (np.abs(runs.mean(axis=(1,2))/h-.31)<.07)
    return good.sum()>=4


def _center(component):
    (x,y),h,labels,k,left = component
    cols = np.nonzero(labels[:round(.06*h)]==k)[1]
    if not len(cols) or np.ptp(cols)>.48*h:
        return None
    apex = left+float(cols.mean())
    if abs(apex-x)>.18*h:
        return None
    return (x+apex)*.5,y


def confirm(image,anchor,target,search=None):
    """Keep the original appearance constraint even when the fins rotate.

    Only for a previously tracked shelf target. Reject partial outlines,
    multiple candidates and shapes that no longer match the original body.
    """
    if target.initial>=120 or target.measured_split:
        return None
    candidates = list(_components(image,anchor,target.height))
    if len(candidates)!=1:
        return None
    box = candidates[0]
    if search is not None:
        # A second reference must never resolve a two-balloon ambiguity
        # just by moving the search window past the other candidate.
        first = list(_components(image,search,target.height))
        if len(first)!=1 or first[0][:2]!=box[:2]:
            return None
    h = box[1]
    if not .9<=h/target.height<=1.1 or not .70<=h/target.initial<=1.45:
        return None
    center = _center(box)
    if center is None or dist(center,anchor)>12 or not _striped(image,box):
        return None
    ref = target.ref
    scale = h/target.unit
    u,v = ref.u+9,ref.v+9
    m = np.array([[scale,0,center[0]-u*scale],[0,scale,center[1]-v*scale]])
    tile = cv.warpAffine(image,m,(2*u+1,2*v+1),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    area = features(tile)
    scores = cv.matchTemplate(area,ref.target,cv.TM_CCOEFF_NORMED)
    _,peak,_,(i,j) = cv.minMaxLoc(scores)
    if not peak>=.42 or abs(i-9)>8 or abs(j-9)>4:
        return None
    body = area[j:j+2*ref.v+1,i:i+2*ref.u+1,0]
    if (body[ref.target[:,:,0]>.25]>.15).mean()<.65:
        return None
    target.height = h
    return center
