"""One yellow outline. Immutable appearance with a rotation check at close range."""
from math import dist
from itertools import combinations
from dataclasses import replace
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]/"gyro_d3"))
from cover import Reference, features
import near_pose


def _components(image, anchor, height):
    """Propose a scale from a connected outline. Don't choose the nearest of two."""
    x,y = map(round,anchor)
    r = round(height*.8)+32
    if min(x,y,1919-x,1079-y)<r:
        return
    crop = image[y-r:y+r+1,x-r:x+r+1]
    b,g,red = crop.astype(np.int16).transpose(2,0,1)
    mask = ((np.minimum(g,red)-b>24) & (g>60)).astype(np.uint8)
    _,labels,boxes,_ = cv.connectedComponentsWithStats(mask)
    for k,(i,j,w,h,area) in enumerate(boxes[1:],1):
        if (i*j==0 or max(i+w,j+h)>=2*r+1 or not .82*height<=h<=1.18*height
                or not .42*h<=w<=1.05*h or not .29*h*h<=area<=.82*h*h):
            continue
        center = (float(x-r+i+w/2),float(y-r+j+h/2))
        if dist(center,anchor)<=32:
            yield center,int(h),labels[j:j+round(1.12*height),i:i+w],k,float(x-r+i)


def outlines(image,anchor,height):
    for center,h,*_ in _components(image,anchor,height):
        yield center,h


def _bands(patch):
    # Four dark horizontal stripes across a yellow center column.
    black = patch[:,10:18,0].mean(axis=1)<.22
    edges = np.flatnonzero(np.diff(black.astype(int)))
    spacing = np.diff(edges[::2])
    return (not black[0] and not black[-1] and len(edges)==8
            and np.all((spacing>=6)&(spacing<=12)))


def _body(component,previous,image,template):
    # Derive the axis from the apex. The stripes can slide sideways as
    # the balloon rotates. Never use the stripe center as the aim point.
    (cx,cy),h,labels,k,left = component
    if previous<100:
        return None
    top = cy-h/2
    _,cols = np.where(labels[:round(.04*h)]==k)
    x = left+float(np.mean(cols))
    if abs(x-cx)>.10*h or np.ptp(cols)>.4*h:
        return None
    if h<.93*previous:
        # A narrow occlusion can separate the feet from the torso. Require
        # visible yellow support below the gap, not a guessed missing height.
        support = np.flatnonzero(np.sum(labels[h:]!=0,axis=1)>.12*previous)
        if (len(support)<.035*previous or support[0]>.055*previous or
                np.max(np.diff(support))>3):
            return None
        h += int(support[-1]+1)
    if not .93*previous<=h<=1.07*previous:
        return None
    y = top+h/2
    scale = h/80
    transform = np.array([[scale,0,x-26*scale],[0,scale,y-30*scale]])
    tile = cv.warpAffine(image,transform,(52,50),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    area = features(tile)
    scores = cv.matchTemplate(area,template,cv.TM_CCOEFF_NORMED)
    _,peak,_,(u,v) = cv.minMaxLoc(scores)
    if peak<.64 or abs(u-12)>9 or abs(v-4)>2:
        return None
    scores[max(0,v-3):v+4,max(0,u-3):u+4] = -1
    patch = area[v:v+42,u:u+28]
    if peak-scores.max()<.12 or not _bands(patch):
        return None
    if any(cv.matchTemplate(patch[i:i+10],template[i:i+10],cv.TM_CCOEFF_NORMED)[0,0]<.45
           for i in (0,9,18,27)):
        return None
    return (x,y+(v-4)*scale),h,u-12


def _stripe_stack(image,anchor,height,previous=None):
    """Resolve one side-on view using four bars, the crown and the base.

    The first/last stripe gap spans roughly a third of the visible height.
    Calibration and shape limits are provisional at 1080p. A second plausible
    stack is ambiguous, even if one happens to be closer than the other.
    """
    ax,ay = map(round,anchor)
    r = round(.68*height)+32
    if min(ax,ay,1919-ax,1079-ay)<r:
        return
    b,g,red = image[ay-r:ay+r+1,ax-r:ax+r+1].astype(np.int16).transpose(2,0,1)
    mask = (g<75)&(red<85)&(b>=g+4)&(b<138)
    _,_,boxes,_ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    bars = [(l+w/2,t+h/2,w) for l,t,w,h,a in boxes[1:]
            if .15*height<w<.40*height and .025*height<h<.16*height and
            a>.003*height**2 and abs(l+w/2-r)<.24*height+24 and abs(t+h/2-r)<.26*height+24]
    bars.sort(key=lambda p:p[1])
    groups = []
    if len(bars)>8:
        return
    for stack in combinations(bars,4):
        u,v,w = np.array(stack).T
        h = (v[-1]-v[0])*3.05
        x = np.mean(u)
        y = (v[0]+v[-1])*.5+.032*h
        if (not .89<=h/height<=1.11 or np.ptp(w)>.08*h or
                np.max(np.abs(np.diff(u)))>.065*h or np.ptp(np.diff(v))>.035*h
                or abs(y-r)>25):
            continue
        groups.append((x,y,h,u[-1]-u[0],np.mean(w)))
    if len(groups)!=1:
        return
    x,y,h,tilt,width = groups[0]
    if previous is None and abs(tilt)<.05*h:
        return
    if previous is not None:
        old_offset,old_tilt,old_width = previous
        if abs(tilt-old_tilt)>7 or abs(width-old_width)>6:
            return
        guess = x+old_offset
    else:
        guess = r
    color = (red>85)&(g>52)&(red+g-2*b>-8)
    upper = (red>100)&(g>85)&(red+g-2*b>10)
    def midpoint(mask,a,b,minimum,maximum):
        center = []
        for j in range(round(y+a*h),round(y+b*h),2):
            row = np.flatnonzero(mask[j])
            row = row[abs(row-guess)<.39*h]
            if len(row)>minimum*h and row[-1]-row[0]<maximum*h:
                center.append((row[0]+row[-1])/2)
        return float(np.median(center)) if len(center)>=3 else None
    crown = midpoint(upper,-.45,-.37,.1,.38)
    base = midpoint(color,.22,.33,.38,.64)
    if base is None:
        return
    if crown is not None and abs(crown-guess)<.12*h:
        tx = .55*crown+.45*base
    else:
        tx = base-.6*tilt
    if (abs(tx-guess)>.06*h or abs(tx-x)>.2*h or
            abs(tx-r)>26 or abs(y-r)>26):
        return
    if previous is not None:
        # Smooth only the offset between the rotating bars and the body.
        # The measured image displacement itself stays on the current frame.
        tx = guess+.3*(tx-guess)
    return (ax-r+tx,ay-r+y),round(h),(tx-x,tilt,width)


class Target:
    def __init__(self,image,seed):
        # D3 checks the gap to a competing peak five pixels away. At
        # close range that distance can fall within the same broad peak.
        # Normalize large initial templates, preserving the ambiguity test.
        if not 60<=seed.h<=330:
            raise ValueError("対象の初期全高は60〜330pxです。")
        self.unit = 80. if seed.h>=120 else seed.h
        base = seed
        if seed.h>self.unit:
            scale = self.unit/seed.h
            m = np.array([[scale,0,960-seed.x*scale],[0,scale,540-seed.y*scale]])
            normalized = cv.warpAffine(image,m,(1920,1080))
            base = replace(seed,x=960,y=540,h=self.unit)
        else:
            normalized = image
        self.ref = Reference(normalized,base)
        self.ref.span = 13
        self.height = self.initial = seed.h
        # In the 80px-high coordinate system, the four bands span
        # x=[-14,14), y=[-26,16). Keep the original patch for all frames.
        patch = self.ref.target[17:59,16:44]
        self.body = patch if seed.h>=120 and _bands(patch) else None
        self.previous_shift = None
        self.side = None
        if seed.h>=120:
            found = _stripe_stack(image,(seed.x,seed.y),seed.h)
            if found and dist(found[0],(seed.x,seed.y))<=6:
                self.side = found[2]
        if not self.ref.valid or self.ref.locate(normalized,base.x,base.y) is None:
            raise ValueError("選択対象の位置、大きさ、外観を確認してください。")
        self.check_pose = False
        short = False
        if self.side is None and self.body is not None:
            # The underside and feet may be separated by a strip of ink.
            # Do not rescale the entire identity from a truncated torso.
            proposals = list(outlines(image,(seed.x,seed.y),seed.h))
            short = (len(proposals)==1 and proposals[0][1]<.92*seed.h
                     and abs(proposals[0][0][1]-proposals[0][1]/2
                             -(seed.y-seed.h/2))<=.05*seed.h)
            self.check_pose = near_pose.tilted(self.ref.target)
        anchor = seed.x,seed.y
        hit = self.locate(image,anchor)
        if short and not self.check_pose and (hit is None or dist(hit,anchor)>6):
            # Prefer the established match for a frontal view when it
            # already agrees with the click. Choose once, never after loss.
            self.height,self.previous_shift = self.initial,None
            self.check_pose = True
            hit = self.locate(image,anchor)
        if hit is None or dist(hit,anchor)>6:
            raise ValueError("選択対象の位置、大きさ、外観を確認してください。")

    def _same_side(self,image,center,h):
        # Keep the original D3 template. A plausible barcode or a surviving
        # outline alone does not establish that this is the selected object.
        s = h/self.unit
        x,y = center
        u,v = self.ref.u,self.ref.v
        m = np.array([[s,0,x-u*s],[0,s,y-v*s]])
        crop = cv.warpAffine(image,m,(2*u+1,2*v+1),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        current = features(crop)
        original = self.ref.target
        a,b = original[:,:,0]>.25,current[:,:,0]>.25
        return (np.sum(a&b)>=.44*np.sum(a|b) and b[59:69,17:44].mean()>=.5
                and b[20:64,15:46].mean()>=.4
                and cv.matchTemplate(current,original,cv.TM_CCOEFF_NORMED)[0,0]>=.32)

    def locate(self,image,anchor):
        if self.check_pose:
            result = near_pose.locate(image,anchor,self.ref.target,self.height)
            if (not result or not .70<=result[1]/self.initial<=1.45
                    or not _bands(result[2])):
                return None
            self.height = result[1]
            return result[0]
        if self.side is not None:
            measured = _stripe_stack(image,anchor,self.height,self.side)
            if measured is None or not .70<=measured[1]/self.initial<=1.45:
                return None
            center,height,side = measured
            if not self._same_side(image,center,height):
                return None
            self.height,self.side = height,side
            return center
        previous_shift,self.previous_shift = self.previous_shift,None
        candidates = list(_components(image,anchor,self.height))
        if len(candidates)!=1:
            return None
        (x,y),h = candidates[0][:2]
        body = _body(candidates[0],self.height,image,self.body) if self.body is not None else None
        scale = h/self.unit
        if not .70<=h/self.initial<=1.45:
            return None
        # Normalize only the search crop. D3 accepts a centered 400px patch.
        # Padding is outside the template search, never sampled.
        a = np.array([[scale,0,x-200*scale],[0,scale,y-200*scale]])
        tile = cv.warpAffine(image,a,(400,400),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        match = self.ref.locate(tile)
        if match is None:
            # Both the current frame and its predecessor must independently
            # agree with the original bands and show a continuous rotation.
            if (body is None or previous_shift is None or abs(body[2]-previous_shift)>3
                    or dist(body[0],anchor)>32 or not .70<=body[1]/self.initial<=1.45):
                return None
            self.height,self.previous_shift = body[1:]
            return body[0]
        dx,dy = (match[0]-960)*scale,(match[1]-540)*scale
        if np.hypot(dx,dy)>min(10,.13*h):
            return None
        self.height = h
        if body:
            self.previous_shift = body[2]
        return x+dx*.5,y+dy*.5
