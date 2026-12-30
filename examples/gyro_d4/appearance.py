"""One yellow outline. Immutable appearance with a rotation check at close range."""
from contextvars import ContextVar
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
from scale_track import ScaleTrack


# Replay can opt into sharing exact pixel measurements for one click.
# A worker and a separate trial never inherit the caller's scratch space.
click_work = ContextVar("click_work",default=None)


def _labels(crop):
    b,g,red = cv.split(crop)
    mask = cv.bitwise_and(cv.compare(cv.subtract(cv.min(g,red),b),24,cv.CMP_GT),
                          cv.compare(g,60,cv.CMP_GT))
    _,labels,boxes,_ = cv.connectedComponentsWithStats(mask)
    return labels,boxes


def _components(image, anchor, height, *, coarse=False, torso=False, include_slim=False):
    """Propose a scale from a connected outline. Don't choose the nearest of two."""
    x,y = map(round,anchor)
    r = 210 if height is None else round(height*.8)+32
    # Clip unused search padding, never the visible outline. Reject any
    # component touching the actual crop boundary in the loop below.
    left,top = max(0,x-r),max(0,y-r)
    if not (0<=x<1920 and 0<=y<1080):
        return
    crop = image[top:y+r+1,left:x+r+1]
    work = click_work.get()
    if work is not None and image is work.image:
        key = left,top,crop.shape
        if key not in work.labels:
            work.labels[key] = _labels(crop)
        labels,boxes = work.labels[key]
    else:
        labels,boxes = _labels(crop)
    minimum = .25 if height is None or include_slim else .29
    # Skip tiny flecks before entering the Python loop. The same height
    # test remains below together with all shape and ambiguity checks.
    low = 60 if height is None else .82*height
    for k in np.flatnonzero(boxes[1:,3]>=low)+1:
        i,j,w,h,area = boxes[k]
        if (i*j==0 or i+w>=crop.shape[1] or j+h>=crop.shape[0]
                or not .42*h<=w<=1.05*h or not minimum*h*h<=area<=.82*h*h):
            continue
        center = (float(left+i+w/2),float(top+j+h/2))
        if height is None:
            # Only a user-requested outline search can widen the initial
            # window. The chosen center still has to pass the ordinary gate.
            dx,dy = (.20,.25) if coarse else (.12,.15)
            if coarse and torso:
                dx,dy = .33,.40
            if (not 60<=h<=330 or abs(center[0]-anchor[0])>dx*h
                    or abs(center[1]-anchor[1])>dy*h):
                continue
        elif not .82*height<=h<=1.18*height or dist(center,anchor)>32:
            continue
        depth = h if height is None else round(1.12*height)
        yield center,int(h),labels[j:j+depth,i:i+w],k,float(left+i)


def outlines(image,anchor,height):
    for center,h,*_ in _components(image,anchor,height):
        yield center,h


def _small_feet(image,center,full,start=None):
    """Require real yellow support on both sides below the detached torso."""
    x = round(center[0])
    stop = round(center[1]+(full-1)/2)+1
    w = round(.22*full)
    first = stop-3 if start is None else start
    if min(x,1919-x)<w or not 0<first<stop<1080:
        return False
    b,g,r = image[first:stop,x-w:x+w].astype(np.int16).transpose(2,0,1)
    yellow = (np.minimum(g,r)-b>24)&(g>60)
    # A broad yellow strip replacing the feet can preserve most of the
    # template. Check the taper at the measured lower edge on every frame.
    if not yellow[-3:].any() or yellow[-2:].sum(axis=1).max()>=.16*full:
        return False
    if start is None:
        return True
    support = np.minimum(yellow[:,:w].sum(axis=1),yellow[:,w:].sum(axis=1))
    rows = np.flatnonzero(support>=.05*full)
    return (len(rows)>=.045*full and rows[0]<=.08*full
            and np.all(np.diff(rows)==1))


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
    if peak-scores.max()<.12 or not near_pose.four_bands(patch):
        return None
    if any(cv.matchTemplate(patch[i:i+10],template[i:i+10],cv.TM_CCOEFF_NORMED)[0,0]<.45
           for i in (0,9,18,27)):
        return None
    return (x,y+(v-4)*scale),h,u-12


def _stripe_stack(image,anchor,height,previous=None,*,allow_offset=True):
    """Resolve one side-on view using four bars, the crown and the base.

    The first/last stripe gap spans roughly a third of the visible height.
    Calibration and shape limits are provisional at 1080p. A second plausible
    stack is ambiguous, even if one happens to be closer than the other.
    """
    ax,ay = map(round,anchor)
    r = round(.68*height)+32
    if not (0<=ax<1920 and 0<=ay<1080):
        return
    left,top = max(0,ax-r),max(0,ay-r)
    rx,ry = ax-left,ay-top
    b,g,red = cv.split(image[top:ay+r+1,left:ax+r+1].astype(np.int16))
    mask = (g<75)&(red<85)&(b>=g+4)&(b<138)
    _,_,boxes,_ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    widths = boxes[1:,2]
    possible = boxes[1:][(widths>.15*height)&(widths<.40*height)]
    bars = [(l+w/2,t+h/2,w) for l,t,w,h,a in possible
            if .025*height<h<.16*height and a>.003*height**2
            and abs(l+w/2-rx)<.24*height+24 and abs(t+h/2-ry)<.26*height+24]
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
                or abs(y-ry)>25):
            continue
        groups.append((x,y,h,u[-1]-u[0],np.mean(w)))
    if len(groups)!=1:
        return
    x,y,h,tilt,width = groups[0]
    if min(top+y,1079-top-y)<.54*h:
        return
    if previous is not None:
        # Compare pose and stripe width in the current scale. Expansion
        # itself must not look like a sudden rotation or another target.
        old_offset,old_tilt,old_width = (value*h/height for value in previous)
        if abs(tilt-old_tilt)>7 or abs(width-old_width)>6:
            return
        guess = x+old_offset
    else:
        guess = rx
    color = (red>85)&(g>52)&(red+g-2*b>-8)
    upper = (red>100)&(g>85)&(red+g-2*b>10)
    def midpoint(mask,a,b,minimum,maximum,stride=2):
        center = []
        for j in range(round(y+a*h),round(y+b*h),stride):
            row = np.flatnonzero(mask[j])
            row = row[abs(row-guess)<.39*h]
            if len(row)>minimum*h and row[-1]-row[0]<maximum*h:
                center.append((row[0]+row[-1])/2)
        return float(np.median(center)) if len(center)>=3 else None
    crown = midpoint(upper,-.45,-.37,.1,.38)
    base = midpoint(color,.22,.33,.38,.64)
    if base is None and previous is not None and crown is not None:
        # A strong pitch angle leaves only the top of the base in view.
        # Check adjacent rows and agree with the existing orientation.
        dense = midpoint(color,.22,.33,.38,.64,1)
        if dense is not None and abs(dense-.6*tilt-guess)<.04*h:
            base = dense
    if base is None:
        return
    if crown is not None and abs(crown-guess)<.12*h:
        tx = .55*crown+.45*base
    else:
        tx = base-.6*tilt
    if previous is None and abs(tilt)<.05*h:
        # A turning balloon may have upright bars displaced from its axis.
        # Require independent support from the crown and base at the click.
        if (not allow_offset or crown is None or abs(crown-base)>.065*h or abs(tx-x)<.05*h
                or abs(tx-rx)>.035*h or abs(y-ry)>.025*h):
            return
    if (abs(tx-guess)>.06*h or abs(tx-x)>.2*h or
            abs(tx-rx)>26 or min(left+tx,1919-left-tx)<.38*h):
        return
    if previous is not None:
        # Smooth only the offset between the rotating bars and the body.
        # The measured image displacement itself stays on the current frame.
        tx = guess+.3*(tx-guess)
        # The fin may bias the broad crown as the bars become level.
        # A narrow tip gives a second axis only when the base agrees.
        if abs(tilt)<.04*h and crown is not None:
            tip = midpoint(upper,-.50,-.46,.04,.24)
            if (tip is not None and np.ptp([tx,tip,crown,base])<.06*h
                    and abs(tip-rx)<=26 and abs(tip-x)<.2*h
                    and min(left+tip,1919-left-tip)>=.38*h):
                tx = .5*(tx+tip)
    return (left+tx,top+y),round(h),(tx-x,tilt,width)


class Target:
    def __init__(self,image,seed,*,measured_split=False,match_pool=None,verify_clipped=None,
                 verify_slim=None):
        self.verify_slim = verify_slim
        self.verify_clipped = None
        self.match_pool = match_pool
        # D3 checks the gap to a competing peak five pixels away. At
        # close range that distance can fall within the same broad peak.
        # Normalize large initial templates, preserving the ambiguity test.
        if not 60<=seed.h<=330:
            raise ValueError("対象の初期全高は60〜330pxです。")
        # A measured split requires the same 80px four-bar template at
        # smaller sizes too. Never treat the detached torso as full height.
        normalized_body = seed.h>=120 or (measured_split and seed.h>=90)
        self.unit = 80. if normalized_body else seed.h
        stripes = None
        if match_pool is not None and seed.h>=120:
            stripes = match_pool.submit(_stripe_stack,image,(seed.x,seed.y),seed.h,
                                        allow_offset=not measured_split)
        base = seed
        centered = seed.h>self.unit and float(seed.h).is_integer()
        if seed.h>self.unit:
            # Only the central search window enters the reference and the
            # first match. Its widest half-extent is 43 + 13 pixels.
            scale = self.unit/seed.h
            w,h = (80,80) if centered else (960,540)
            m = np.array([[scale,0,w-seed.x*scale],[0,scale,h-seed.y*scale]])
            normalized = cv.warpAffine(image,m,(2*w,2*h))
            base = replace(seed,x=960,y=540,h=self.unit)
        else:
            normalized = image
        self.ref = Reference(normalized,base,centered=centered)
        self.ref.span = 13
        self.height = self.initial = seed.h
        # In the 80px-high coordinate system, the four bands span
        # x=[-14,14), y=[-26,16). Keep the original patch for all frames.
        patch = self.ref.target[17:59,16:44]
        self.body = patch if normalized_body and near_pose.four_bands(patch) else None
        self.previous_shift = None
        self.rim_steps = 0
        self.side = None
        if seed.h>=120:
            # A gap below a frontal torso can displace its stripe axis.
            # On such a click require actual tilt to enter the side view.
            found = (stripes.result() if stripes is not None else
                     _stripe_stack(image,(seed.x,seed.y),seed.h,allow_offset=not measured_split))
            if found and dist(found[0],(seed.x,seed.y))<=6:
                self.side = found[2]
        check = None
        if self.ref.valid and match_pool is not None and click_work.get() is not None:
            # The reference pixels and search span are now immutable. The
            # click test and self-check use separate read-only search windows.
            check = match_pool.submit(self.ref.locate,normalized,base.x,base.y,centered=centered)
        elif not self.ref.valid or self.ref.locate(normalized,base.x,base.y,centered=centered) is None:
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
        self.scale = ScaleTrack(image,seed)
        self.measured_split = measured_split and self.side is None
        if self.measured_split:
            if self.body is None:
                if check is not None and check.result() is None:
                    raise ValueError("選択対象の位置、大きさ、外観を確認してください。")
                raise ValueError("選択対象の縞を確認できません。")
            self.check_pose = True
            self.scale.calibrate_split(image,anchor)
            self.scale.split = True
        hit = self.locate(image,anchor)
        if check is not None and check.result() is None:
            raise ValueError("選択対象の位置、大きさ、外観を確認してください。")
        if short and not self.check_pose and (hit is None or dist(hit,anchor)>6):
            # Prefer the established match for a frontal view when it
            # already agrees with the click. Choose once, never after loss.
            self.height,self.previous_shift = self.initial,None
            self.check_pose = True
            self.scale.recent.clear()
            hit = self.locate(image,anchor)
        if hit is None or dist(hit,anchor)>6:
            raise ValueError("選択対象の位置、大きさ、外観を確認してください。")
        if not measured_split and short and self.check_pose and near_pose.extent(image,anchor,seed.h):
            self.scale.calibrate_split(image,anchor)

        # Optional second measurement is for established tracks only.
        self.verify_clipped = verify_clipped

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

    def _tile_match(self,image,x,y,h):
        scale = h/self.unit
        # Translate the horizontal origin by a whole template period.
        # This shifts the source by an integer number of pixels, keeping
        # OpenCV's separate rounding of the horizontal affine offsets.
        radius = 200-int(self.unit) if float(self.unit).is_integer() else 200
        a = np.array([[scale,0,x-radius*scale],[0,scale,y-radius*scale]])
        tile = cv.warpAffine(image,a,(2*radius,2*radius),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        return self.ref.locate(tile,centered=True)

    def anticipate(self,image,previous,height):
        # Read only immutable template data. No tracking state is updated.
        bodies = list(_components(image,previous,height))
        if len(bodies)==1:
            (x,y),h = bodies[0][:2]
            return x,y,h,self._tile_match(image,x,y,h)

    def locate(self,image,anchor,candidate=None):
        self.scale_stop = ""
        previous = self.height,self.side,self.previous_shift,self.rim_steps
        split = self.scale.fast_split(image,anchor)
        center = self._match(image,anchor,split,candidate)
        if center is None:
            return None
        self.scale_stop = self.scale.accept(image,center,self.height,self.ref,self.unit,split)
        if self.scale_stop:
            self.height,self.side,self.previous_shift,self.rim_steps = previous
            return None
        return center

    def _match(self,image,anchor,split,candidate):
        rim_allowed = (self.initial>=120 and self.height>=120 and self.rim_steps<3
                       and len(self.scale.recent)>=3
                       and max(self.scale.recent)<=1.06*min(self.scale.recent))
        if self.check_pose:
            proposal = self.scale.proposal(image,anchor,self.height,split)
            result = near_pose.profile(image,anchor,self.ref.target,self.height,proposal,split,
                                       measured=self.measured_split,check_rim=rim_allowed,
                                       match_pool=self.match_pool)
            if not result:
                return None
            center,h,patch,rim = result
            if not near_pose.four_bands(patch):
                if not (self.verify_clipped and self.measured_split and split and not rim
                        and len(self.scale.recent)>=3 and abs(h-self.height)<=.05*self.height
                        and self.verify_clipped(image,center,h,patch)):
                    return None
            if self.measured_split and self.scale.recent:
                if self.initial<120 and not _small_feet(image,center,h):
                    return None
                center = near_pose.refine_axis(image,center,h)
                if dist(center,anchor)>32:
                    return None
            self.rim_steps = self.rim_steps+1 if rim else 0
            self.height = h
            return center
        if self.side is not None:
            measured = _stripe_stack(image,anchor,self.height,self.side)
            if measured is None:
                return None
            center,height,side = measured
            if not self._same_side(image,center,height):
                return None
            self.height,self.side = height,side
            return center
        previous_shift,self.previous_shift = self.previous_shift,None
        # Only the opt-in frontal verifier accepts sparse yellow coverage.
        # Keep all candidates for the uniqueness check before verification.
        slim = self.verify_slim if self.initial<120 else None
        candidates = list(_components(image,anchor,self.height,include_slim=slim is not None))
        if (not candidates and rim_allowed and self.body is not None
                and (previous_shift is not None or self.rim_steps)):
            # The outer rim may join the fin to a large wall component.
            # Never resolve a second outline by switching to the torso.
            result = near_pose.profile(image,anchor,self.ref.target,self.height,split=True,
                                       check_rim=True,require_rim=True,match_pool=self.match_pool)
            if result is not None:
                center,self.height,_,_ = result
                self.rim_steps += 1
                return center
        if len(candidates)!=1:
            return None
        self.rim_steps = 0
        (x,y),h = candidates[0][:2]
        if slim is not None:
            labels,k = candidates[0][2:4]
            if np.count_nonzero(labels[:h]==k)<.29*h*h and not slim(image,(x,y),h):
                return None
        body = _body(candidates[0],self.height,image,self.body) if self.body is not None else None
        scale = h/self.unit
        # The actual flow-guided search must still find exactly one outline.
        # Share only its pure template result, keyed by the complete crop.
        if candidate is None or candidate[:3]!=(x,y,h):
            match = self._tile_match(image,x,y,h)
        else:
            match = candidate[3]
        steady = (body is not None and previous_shift is not None
                  and abs(body[2]-previous_shift)<=3)
        if match is None:
            # Both the current frame and its predecessor must independently
            # agree with the original bands and show a continuous rotation.
            if not steady or dist(body[0],anchor)>32:
                return None
            self.height,self.previous_shift = body[1:]
            # A leaning apex and the bounding box can straddle the axis.
            # Only combine the two when the stripe displacement agrees.
            bx,by = body[0]
            if (body[1]==h and abs(x-bx)>.04*h and abs(x-bx-body[2]*scale)<=.035*h
                    and dist(((x+bx)/2,by),anchor)<=32):
                return (x+bx)/2,by
            return body[0]
        dx,dy = (match[0]-960)*scale,(match[1]-540)*scale
        if steady and body[1]==h:
            # An asymmetric fin can move the box without moving the torso.
            # Trust the original template only when the apex agrees.
            center = x+dx,y+dy*.5
            if (abs(dx)<=.08*h and abs(dy)<=.05*h and dist(center,anchor)<=32
                    and dist(center,body[0])<=.06*h):
                self.height,self.previous_shift = body[1:]
                return center
        if np.hypot(dx,dy)>min(10,.13*h):
            return None
        self.height = h
        if body:
            self.previous_shift = body[2]
        return x+dx*.5,y+dy*.5
