"""Post-release observations only. No commands, permissions or hit decisions.

Match the selected target's original color and edges. Never replace the
template with an occluded observation. In the live experiment, each held
frame is searched independently near the screen center, after release.
"""
from collections import deque
from math import hypot, isfinite
from statistics import median

import cv2 as cv
import numpy as np

import marker


_BYTE = np.arange(256,dtype=np.float32)
_YELLOW = np.clip((_BYTE-6)/38,0,1)
_LIGHT = np.clip((_BYTE-90)/90,-1,1)


def features(patch):
    # LUTs cover all byte inputs. Negative chroma and zero both map to 0.
    if patch.dtype==np.uint8:
        b,g,r = cv.split(patch)
        yellow = cv.LUT(cv.subtract(cv.min(g,r),b),_YELLOW)
        contrast = cv.LUT(g,_LIGHT)
        g = g.astype(np.float32)
    else:
        b,g,r = cv.split(patch.astype(np.float32))
        yellow = np.clip((np.minimum(g,r)-b-6)/38,0,1)
        contrast = np.clip((g-90)/90,-1,1)
    body = cv.GaussianBlur(yellow,(3,3),.7)
    light = cv.GaussianBlur(g,(3,3),.9)
    dx = cv.Sobel(light,cv.CV_32F,1,0)
    dy = cv.Sobel(light,cv.CV_32F,0,1)
    return cv.merge([body*.5,(body-.5)*contrast*.25,
                     np.clip(dx/240,-1,1)*.6,np.clip(dy/240,-1,1)*.6])


def _patch(image,x,y,u,v):
    x,y = round(x),round(y)
    if x-u<0 or y-v<0 or x+u>=image.shape[1] or y+v>=image.shape[0]:
        return None
    return image[y-v:y+v+1,x-u:x+u+1]


class Reference:
    """Fixed size and appearance. A poor fit always returns no measurement."""
    span = 18

    def __init__(self,frame,box,*,centered=False):
        shape = (160,160,3) if centered else (1080,1920,3)
        if (frame.shape!=shape or frame.dtype!=np.uint8 or
                not 60<=box.h<=330 or not all(isfinite(x) for x in (box.x,box.y))):
            raise ValueError("参照画像かバルーンの大きさが不正です。")
        self.u,self.v = round(.37*box.h),round(.54*box.h)
        tile = _patch(frame,box.x-960+shape[1]//2,box.y-540+shape[0]//2,self.u,self.v)
        if tile is None:
            raise ValueError("バルーンの外周が画面からはみ出しています。")
        self.target = features(tile)
        self.fx,self.fy = box.x-round(box.x),box.y-round(box.y)
        self.valid = (np.mean(self.target[:,:,0]>.25)>.15
                      and self.target[:,:,0].std()>.10)

    def locate(self, image, x=960., y=540.,*,centered=False):
        """Return full pixels for a full frame or a centered search crop."""
        if centered:
            size = image.shape[0]
            shape_ok = image.shape==(size,size,3) and 160<=size<=400 and size%2==0
        else:
            shape_ok = image.shape in ((1080,1920,3),(400,400,3))
        if image.dtype!=np.uint8 or not shape_ok:
            raise ValueError("照合画像のサイズを確認してください。")
        k,u,v = self.span,self.u,self.v
        tile = _patch(image,x-960+image.shape[1]//2,y-540+image.shape[0]//2,u+k,v+k)
        if tile is None or not self.valid:
            return None
        ref = self.target
        area = features(tile)
        scores = cv.matchTemplate(area,ref,cv.TM_CCOEFF_NORMED)
        _,peak,_,(i,j) = cv.minMaxLoc(scores)
        if not peak>=.32 or min(i,j,2*k-i,2*k-j)==0:
            return None
        scores[max(0,j-4):j+5,max(0,i-4):i+5] = -1
        if not peak-scores.max()>=.12:
            return None
        patch = area[j:j+2*v+1,i:i+2*u+1]
        # A matching wall or a surviving strip on just one side is insufficient.
        for region in (np.s_[:v],np.s_[v+1:],np.s_[:,:u],np.s_[:,u+1:]):
            a,b = ref[region],patch[region]
            if not cv.matchTemplate(b,a,cv.TM_CCOEFF_NORMED)[0,0]>=.18:
                return None
            yellow = a[:,:,0]>.25
            if not yellow.any() or np.mean(b[:,:,0][yellow]>.15)<.28:
                return None
        return round(x)+i-k+self.fx,round(y)+j-k+self.fy


def stable(rows, total, limit=2.5):
    if len(rows)<10 or 5*len(rows)<4*total:
        return None
    a,b = map(float,map(median,zip(*rows)))
    if any(not hypot(u-a,v-b)<=limit for u,v in rows):
        return None
    return dict(dx=a,dy=b,error=hypot(a,b),matched=len(rows),total=total)


class HeldView:
    """RAM only. A bounded buffer, cleared even on abort, never serialized."""
    def __init__(self, click_frame, box):
        self.reference = Reference(click_frame,box)
        self.frames = deque(maxlen=48)

    def keep(self, t, image):
        self.frames.append((t,image[340:740,760:1160].copy()))

    def after_release(self,times):
        try:
            if (len(times)<12 or any(not isfinite(t) for t in times)
                    or any(not 0<b-a<=.035 for a,b in zip(times,times[1:]))):
                return None
            chosen = [(t,a) for t,a in self.frames if times[0]<=t<=times[-1]]
            if [t for t,_ in chosen]!=times:
                return None
            ref = self.reference
            centers,markers,gaps = [],[],[]
            for _,image in chosen:
                b = ref.locate(image)
                m = marker.locate_crop(image)
                if b:
                    centers.append((b[0]-960,b[1]-540))
                if m:
                    markers.append((m[0]-960,m[1]-540))
                if b and m:
                    gaps.append((b[0]-m[0],b[1]-m[1]))
            n = len(chosen)
            center = stable(centers,n)
            sight = stable(markers,n)
            gap = stable(gaps,n) if center and sight else None
            return dict(frames=n,centers=len(centers),markers=len(markers),paired=len(gaps),
                        screen=center,marker=sight,relative=gap)
        finally:
            self.clear()

    def clear(self):
        self.reference = None
        self.frames.clear()
