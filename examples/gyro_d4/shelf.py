"""Optional motion reference on the underside of the selected shelf.

Find dark vertical support ends below the initial balloon. No position
labels are supplied. A rejected support cannot be reacquired mid-track.
"""
from math import dist, hypot

import cv2 as cv
import numpy as np


def _candidates(image,x,y,h,*,wide=False):
    # Only the independent parallax check uses a wider initial search.
    bottom = 2.05 if wide else 1.72
    if not 60<=h<=130 or y+bottom*h>=1080:
        return
    radius = min(8*h,700) if wide else min(4.5*h,395)
    left,top = max(0,round(x-radius)),round(y+.5*h)
    crop = image[top:round(y+bottom*h),left:round(x+radius)]
    scale = 100/h
    gray = cv.cvtColor(cv.resize(crop,None,fx=scale,fy=scale),cv.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    # On both sides of the post, and immediately below its foot, expect
    # a lighter wall. A broad dark shelf edge must also be visible above.
    for w in (4,7):
        col = cv.blur(g,(2*w+1,28))
        base = cv.blur(g,(2*w+1,10))
        flank = np.minimum(np.roll(col,2*w+5,1),np.roll(col,-2*w-5,1))
        below = np.roll(base,-22,0)
        foot = np.roll(base,-9,0)
        score = flank-col+np.minimum(below-col,below-foot)
        score[(col>=37)|(below<31)|(below-foot<10)|(flank-col<6)] = 0
        score[:25] = score[112 if wide else 82:] = 0
        score[:,:32] = score[:,-32:] = 0
        for _ in range(5):
            _,peak,_,(i,j) = cv.minMaxLoc(score)
            if peak<26:
                break
            score[:,i-32:i+33] = 0
            line = gray[:j-5,max(0,i-80):i+81]
            if line.shape[1]<95 or (line<36).mean(axis=1).max()<.8:
                continue
            yield peak,round(left+i/scale),round(top+(j+14)/scale)


def _tile(image,pos,k):
    x,y = map(round,pos)
    if min(x,y,1919-x,1079-y)<k:
        return None
    return cv.cvtColor(image[y-k:y+k+1,x-k:x+k+1],cv.COLOR_BGR2GRAY)


def _offset(values):
    a,b,c = map(float,values)
    den = a-2*b+c
    return max(-.5,min(.5,(a-c)*.5/den)) if den<-.00001 else 0.


class _Post:
    def __init__(self,pos,patch,radius,*,shade=False):
        self.shade = shade
        self.pos,self.patch,self.radius = pos,patch,radius
        self.last = None

    def advance(self,image):
        # Large searches require a measured, already moving
        # support. Retain the old margin at screen borders.
        wide = self.last is not None and hypot(*self.last)>=16
        k = 59 if wide else 35
        tile = _tile(image,self.pos,k+self.radius)
        if tile is None and wide:
            k = 35
            tile = _tile(image,self.pos,k+self.radius)
        if tile is None:
            return None
        if self.shade:
            tile = np.minimum(tile,45)
        scores = cv.matchTemplate(tile,self.patch,cv.TM_CCOEFF_NORMED)
        _,peak,_,(i,j) = cv.minMaxLoc(scores)
        if not peak>=.77 or min(i,j,2*k-i,2*k-j)==0:
            return None
        x = round(self.pos[0])+i-k+_offset(scores[j,i-1:i+2])
        y = round(self.pos[1])+j-k+_offset(scores[j-1:j+2,i])
        scores[max(0,j-7):j+8,max(0,i-7):i+8] = -1
        margin = peak-scores.max()
        if not margin>=.07:
            return None
        delta = x-self.pos[0],y-self.pos[1]
        if dist((x,y),self.pos)>32:
            if (k==35 or not peak>=.84 or not margin>=.12
                    or hypot(*delta)>56
                    or dist(delta,self.last)>16):
                return None
        self.last = delta
        self.pos = x,y
        return delta


class Shelf:
    def __init__(self,image,seed,*,candidates=None):
        self.posts = []
        self.disagreement = False
        radius = round(seed.h*.27)
        find = _candidates if candidates is None else candidates
        for _,u,v in sorted(find(image,seed.x,seed.y,seed.h),reverse=True):
            if any(abs(u-p.pos[0])<seed.h for p in self.posts):
                continue
            patch = _tile(image,(u,v),radius)
            if patch is None or patch.std()<7:
                continue
            self.posts.append(_Post((u,v),patch,radius))
            if len(self.posts)>=3:
                break

        self.upper = None
        self.checks = 0
        if len(self.posts)==1:
            # A bright foreground edge may slide across a dark support foot.
            # Start a separate fixed template higher up the same post, below
            # the balloon. Clip highlights in both the reference and search.
            x,y = self.posts[0].pos
            area = _tile(image,(x,y),2*radius)
            high = y-round(seed.h/3)
            if (area is not None and (area>120).mean()>.05
                    and high-radius>seed.y+.5*seed.h):
                patch = _tile(image,(x,high),radius)
                if patch is not None:
                    patch = np.minimum(patch,45)
                    if patch.std()>=7:
                        self.upper = _Post((x,high),patch,radius,shade=True)

    def background(self,image,flow):
        """Called after target acceptance only. Never guide search or re-arm."""
        if self.upper is None:
            return flow
        step = self.upper.advance(image)
        if (step is None or self.disagreement
                or (flow is not None and dist(flow,step)>3)):
            self.upper = None
        elif flow is not None:
            self.checks += 1
        elif not self.posts and self.checks>=3:
            return step
        return flow

    def step(self,image,pos):
        # Compare increments within one post, never positions from two
        # different posts. Prefer proximity to limit perspective errors.
        good = []
        for p in self.posts:
            distance = dist(pos,p.pos)
            delta = p.advance(image)
            if delta is not None:
                good.append((distance,delta,p))
        self.posts = [p for _,_,p in good]
        best = min(good,key=lambda a:a[0])[1] if good else None
        self.disagreement = any(dist(best,delta)>6 for _,delta,_ in good)
        return best
