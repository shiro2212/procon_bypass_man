"""Matcher for large frontal balloons with tilt or a broken outline."""
from math import dist
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(1,str(Path(__file__).resolve().parents[1]/"gyro_d3"))
from cover import features
from scale_track import SCALE_STEP, band_span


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


def four_bands(patch):
    # Four dark horizontal stripes across a yellow center column.
    black = patch[:,10:18,0].mean(axis=1)<.22
    edges = np.flatnonzero(np.diff(black.astype(int)))
    spacing = np.diff(edges[::2])
    return (not black[0] and not black[-1] and len(edges)==8
            and np.all((spacing>=6)&(spacing<=12)))


def _prepare(image,anchor,original,height,split):
    s = height/80
    x,y = anchor
    # A 61 x 87 reference plus a 22px search margin on each edge. The
    # accepted silhouette itself must fit fully in the source frame.
    m = np.array([[s,0,x-52*s],[0,s,y-65*s]])
    tile = cv.warpAffine(image,m,(105,131),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    area = features(tile)
    # Exclude more of the changing backdrop when the feet separate.
    # Match the torso, then verify both ends and flanks on the full patch.
    region = np.s_[12:-12,4:-4] if split else np.s_[8:-8]
    return area,tile,(area[region],original[region],cv.TM_CCOEFF_NORMED)


def _search(image,anchor,original,height,split=False,measured=False):
    area,tile,args = _prepare(image,anchor,original,height,split)
    return _peak(anchor,height,measured,area,tile,cv.matchTemplate(*args))


def _peak(anchor,height,measured,area,tile,scores):
    x,y = anchor
    s = height/80
    _,peak,_,(i,j) = cv.minMaxLoc(scores)
    if min(i,j,44-i,44-j)<=0:
        return
    dx = i-22+_vertex(*scores[j,i-1:i+2])
    dy = j-22+_vertex(*scores[j-1:j+2,i])
    center = x+dx*s,y+dy*s
    scores[max(0,j-4):j+5,max(0,i-4):i+5] = -1
    if measured:
        # A copy shifted by one stripe can score almost as highly. Only
        # discard this vertical alias if it lacks a complete four-bar group.
        # Preserve all lateral rivals, ties at other scales and genuine groups.
        for v,u in np.argwhere(scores>=peak-.12):
            if (abs(u-i)<=4 and 7<=abs(v-j)<=11
                    and not four_bands(area[v+17:v+59,u+16:u+44])):
                scores[v,u] = -1
    return peak,center,height,float(scores.max()),area[j:j+87,i:i+61],tile[j:j+87,i:i+61]


def extent(image,center,height):
    """Measure both ends independently of the template's stripe position."""
    x,y = map(round,center)
    w,v = round(.22*height),round(.61*height)
    if min(x,1919-x)<w or min(y,1079-y)<.54*height:
        return
    start = max(0,y-v)
    b,g,r = cv.split(image[start:y+v+1,x-w:x+w+1].astype(np.int16))
    chroma = np.minimum(g,r)-b
    crown = (chroma>24)&(g>60)
    # The feet under the body can be tinted by reflections from the floor.
    feet = (r>85)&(g>52)&(r>b+8)
    # Reject isolated rows of floor or background color.
    upper = crown.sum(axis=1)>.04*height
    lower = feet.sum(axis=1)>.04*height
    tops = np.flatnonzero(upper[:-1]&upper[1:])
    # Keep faint anti-aliased tips only if the next few rows contain
    # a saturated crown. A distant yellowish mark is not part of the head.
    strong = ((chroma>40)&(g>60)).sum(axis=1)>.04*height
    core = np.flatnonzero(strong[:-1]&strong[1:])
    if not len(core):
        return
    tops = tops[tops>=core[0]-round(.02*height)]
    bottoms = np.flatnonzero(lower[:-1]&lower[1:])+1
    if not len(tops) or not len(bottoms):
        return
    top,bottom = start+int(tops[0]),start+int(bottoms[-1])
    h = bottom-top+1
    cy = (top+bottom)/2
    if (0<top<bottom<1079 and .90*height<=h<=1.10*height
            and abs(cy-center[1])<=.055*height):
        return (center[0],cy),h


def refine_axis(image,center,h):
    """Limit lateral drift only if the apex, lower body and match agree."""
    x,y = map(round,center)
    w,v = round(.35*h),round(.5*h)
    if min(x,1919-x)<w or min(y,1079-y)<v:
        return center

    def region(start,end):
        # Only these sampled rows take part in the midpoint calculation.
        rows = image[y+round(start*h):y+round(end*h):2,x-w:x+w+1]
        return cv.split(rows.astype(np.int16))

    def midpoint(rows,lo,hi):
        left = rows.argmax(axis=1)
        right = 2*w-rows[:,::-1].argmax(axis=1)
        valid = (left>0)&(right<2*w)&(rows.sum(axis=1)>lo*h)&(right-left<hi*h)
        if valid.sum()>=3:
            return x-w+float(np.median((left+right)[valid]))/2

    b,g,r = region(-.46,-.37)
    crown = midpoint((r>100)&(g>85)&(r+g-2*b>10),.1,.38)
    b,g,r = region(.22,.33)
    base = midpoint((r>85)&(g>52)&(r+g-2*b>-8),.38,.64)
    if base is None:
        return center
    if crown is None:
        # A warm background can merge with the crown. With a distinct
        # high-chroma tip, favor the midline between that tip and the base.
        b,g,r = region(-.46,-.37)
        tip = midpoint((np.minimum(g,r)-b>40)&(g>60),.1,.38)
        if tip is not None and np.ptp([center[0],tip,base])<.06*h:
            return .25*center[0]+.375*(tip+base),center[1]
    elif np.ptp([center[0],crown,base])<.04*h:
        return .5*center[0]+.25*(crown+base),center[1]
    return center


def _one_sided_overlap(original,patch,bgr,old,clean,halo):
    """Recheck the same peak against the torso when one neighbor enters.

    Keep both flanks of the original and a three-pixel border. Only a
    substantial, one-sided yellow intrusion outside that border qualifies.
    Never restore missing foreground or move a competing peak.
    """
    b,g,r = bgr.astype(np.int16).transpose(2,0,1)
    spill = (np.minimum(g,r)-b>40)&(g>60)&(halo==0)
    left,right = spill[12:-12,:30].sum(),spill[12:-12,31:].sum()
    if max(left,right)<.05*old.sum() or min(left,right)>.1*max(left,right):
        return False
    for part in (np.s_[:,:30],np.s_[:,31:]):
        mask = old[part]
        if mask.sum()<6 or clean[part][mask].mean()<.65:
            return False
    torso = np.s_[12:-12,8:-8]
    if cv.matchTemplate(patch[torso],original[torso],cv.TM_CCOEFF_NORMED)[0,0]<.55:
        return False
    # Ignore only new pixels on the intruding side outside the border.
    side = np.s_[:,:30] if left>right else np.s_[:,31:]
    visible = clean.copy()
    visible[side] &= halo[side]!=0
    return np.sum(old&visible)>=.60*np.sum(old|visible)


def _outer_rim(bgr,patch,original,peak,margin):
    """Permit an upright pale edge only beyond the visible stripe core."""
    if peak<.65 or margin<.16:
        return False
    pale = (bgr[:,:,1]>146)&(bgr[:,:,0]>120)
    # One bright column extends vertically over most of the torso. Reject
    # opposing edges and any such column entering the central quarter-height.
    counts = pale[12:71].mean(axis=0)
    if np.max(counts[20:41])>.40:
        return False
    left,right = counts[:20].max(),counts[-20:].max()
    if min(left,right)>.5 or max(left,right)<.65:
        return False
    old = original[:,:,0]>.25
    current = patch[:,:,0]>.25
    # The pale border can also pass the permissive yellow feature test.
    # Cap its coverage and require independent evidence on both sides.
    visible = current & ~pale
    if (np.sum(old&pale)>.25*old.sum() or np.sum(old&visible)<.85*np.sum(old&~pale)
            or visible[70:81,19:42].mean()<.5):
        return False
    for side in (np.s_[:,:30],np.s_[:,31:]):
        mask = old[side]
        if mask.sum()<6 or visible[side][mask].mean()<.5:
            return False
    if np.sum(old&current)<.85*old.sum():
        return False
    torso = np.s_[17:59,16:44]
    return (four_bands(patch[torso]) and
            cv.matchTemplate(patch[torso],original[torso],cv.TM_CCOEFF_NORMED)[0,0]>=.65)


def locate(image,anchor,original,height,proposal=None,split=False,*,measured=False):
    """Single-frame callers have no history authorizing a partial rim."""
    hit = profile(image,anchor,original,height,proposal,split,measured=measured)
    return None if hit is None else hit[:3]


def profile(image,anchor,original,height,proposal=None,split=False,*,measured=False,
            check_rim=False,require_rim=False,match_pool=None):
    """Return center, height, torso and whether a pale rim needed verification."""
    sizes = [round(height*f) for f in (1.,1-SCALE_STEP,1+SCALE_STEP)]
    if proposal is not None and min(abs(proposal-h) for h in sizes)>.01*height:
        sizes.append(proposal)
    if match_pool is None:
        hits = [_search(image,anchor,original,h,split,measured) for h in sizes]
    else:
        # Only the native correlation of independent crops runs concurrently.
        # Preserve scale order for tie breaks and check every rival as usual.
        jobs = []
        for h in sizes:
            area,tile,args = _prepare(image,anchor,original,h,split)
            jobs.append((h,area,tile,match_pool.submit(cv.matchTemplate,*args)))
        hits = [_peak(anchor,h,measured,area,tile,job.result()) for h,area,tile,job in jobs]
    choices = [hit for hit in hits if hit is not None]
    if not choices:
        return
    peak,center,h,second,patch,bgr = max(choices,key=lambda hit:hit[0])
    x,y = center
    # A minor scale change can shift the peak on the same body. Compare
    # in the same four-pixel radius as in the 80px template. Keep the competing peak test
    # within each scale even for large objects.
    # A marginal score can pass only the stricter, same-position overlap
    # check below. All candidates still participate in the original veto.
    minimum = .50 if measured and split else .55
    if (peak<minimum or dist(center,anchor)>32 or min(x,1919-x)<.38*h
            or min(y,1079-y)<.54*h
            or peak-second<.12 or any(dist(center,p)>max(6.,.05*min(h,h2)) and peak-q<.12
                                     for q,p,h2,*_ in choices)):
        return
    old = original[:,:,0]>.25
    current = patch[:,:,0]>.25
    foot = np.s_[70:81,19:42]
    overlap = np.sum(old&current)/max(1,np.sum(old|current))
    if current[:18,19:42].mean()<.45:
        return
    if peak<.55 or overlap<.60:
        if not (measured and split and np.sum(old&current)>=.80*np.sum(old)):
            return
        # Keep the supported silhouette, excluding low-chroma spill beyond
        # a small halo around the reference. Never restore missing pixels.
        halo = cv.dilate(old.astype(np.uint8),np.ones((7,7),np.uint8))
        clean = current & ((halo!=0)|(patch[:,:,0]>.35))
        overlap = np.sum(old&clean)/max(1,np.sum(old|clean))
        if peak<.55 or overlap<.60:
            if peak-second<.15 or not _one_sided_overlap(original,patch,bgr,old,clean,halo):
                return
    # A thin foot must still cover half its original area. Require
    # stronger torso and full-mask agreement before measuring both ends.
    if current[foot].mean()<.25 and (
            not split or peak<.70 or overlap<.70
            or current[foot].mean()<.5*max(.25,old[foot].mean())):
        return
    # A pale edge crossing a flank is never safe on the bands alone.
    pale = (bgr[12:71,:,1]>146)&(bgr[12:71,:,0]>96)
    rim = max(pale[:,:10].mean(),pale[:,-10:].mean())>.25
    if require_rim and not rim:
        return
    if rim and not (check_rim and split and _outer_rim(bgr,patch,original,peak,peak-second)):
        return
    # On a merged outline, verify the torso inside the bright outer
    # strip. The opposite flank must still match at the full width.
    left = right = 4 if split and measured else 0
    if require_rim:
        if pale[:,:10].mean()>pale[:,-10:].mean():
            left = 10
        else:
            right = 10
    for part in (np.s_[6:76,left:27],np.s_[6:76,-27:patch.shape[1]-right]):
        if cv.matchTemplate(patch[part],original[part],cv.TM_CCOEFF_NORMED)[0,0]<.35:
            return
    if split:
        ends = extent(image,center,h)
        if ends is None or dist(ends[0],anchor)>32:
            return
        center,h = ends
        if rim:
            span = band_span(image,center,h,core=True)
            if (span is None or not .30*h<=span<=.36*h or abs(h-height)>.05*height
                    or dist(center,anchor)>min(16.,.1*height)):
                return
    return center,h,patch[17:59,16:44],rim
