"""One yellow outline, verified against the immutable D3 color/edge patch."""
from math import dist
from dataclasses import replace
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]/"gyro_d3"))
from cover import Reference


def outlines(image, anchor, height):
    """Propose a scale from a connected outline. Don't choose the nearest of two."""
    x,y = map(round,anchor)
    r = round(height*.8)+32
    if min(x,y,1919-x,1079-y)<r:
        return
    crop = image[y-r:y+r+1,x-r:x+r+1]
    b,g,red = crop.astype(np.int16).transpose(2,0,1)
    mask = ((np.minimum(g,red)-b>24) & (g>60)).astype(np.uint8)
    _,_,boxes,_ = cv.connectedComponentsWithStats(mask)
    for i,j,w,h,area in boxes[1:]:
        if (i*j==0 or max(i+w,j+h)>=2*r+1 or not .82*height<=h<=1.18*height
                or not .42*h<=w<=1.05*h or not .29*h*h<=area<=.82*h*h):
            continue
        center = (float(x-r+i+w/2),float(y-r+j+h/2))
        if dist(center,anchor)<=32:
            yield center,int(h)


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
        if (not self.ref.valid or self.ref.locate(normalized,base.x,base.y) is None
                or (hit:=self.locate(image,(seed.x,seed.y))) is None
                or dist(hit,(seed.x,seed.y))>6):
            raise ValueError("選択対象の位置、大きさ、外観を確認してください。")

    def locate(self,image,anchor):
        candidates = list(outlines(image,anchor,self.height))
        if len(candidates)!=1:
            return None
        (x,y),h = candidates[0]
        scale = h/self.unit
        if not .70<=h/self.initial<=1.45:
            return None
        # Normalize only the search crop. D3 accepts a centered 400px patch.
        # Padding is outside the template search, never sampled.
        a = np.array([[scale,0,x-200*scale],[0,scale,y-200*scale]])
        tile = cv.warpAffine(image,a,(400,400),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        match = self.ref.locate(tile)
        if match is None:
            return None
        dx,dy = (match[0]-960)*scale,(match[1]-540)*scale
        if np.hypot(dx,dy)>min(10,.13*h):
            return None
        self.height = h
        return x+dx*.5,y+dy*.5
