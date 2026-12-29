"""Local scale evidence for one selected balloon. Never propose a new center."""
from collections import deque
from statistics import median

import cv2 as cv
import numpy as np


def _band_edges(image, center, height):
    """Vertical edges of dark marks enclosed by yellow.

    Sample several columns because the dark bars can be offset from the
    center. Keep only four enclosed runs with similar spacing. Ignore ends
    touching the background. Require a consistent group of adjacent columns.
    """
    x,y = map(round,center)
    dy = round(.36*height)
    cols = x+np.rint(np.linspace(-.23,.23,23)*height).astype(int)
    if y<dy or y+dy>=1080 or cols[0]<0 or cols[-1]>=1920:
        return None
    b,g,r = image[y-dy:y+round(.26*height)+1,cols].astype(np.int16).transpose(2,0,1)
    yellow = (np.minimum(r,g)-b>20)&(g>60)
    inner = np.maximum.accumulate(yellow,axis=0) & np.maximum.accumulate(yellow[::-1],axis=0)[::-1]
    dark = inner & ~yellow & (g<90) & (r<110) & (b<155)
    return np.diff(np.pad(dark,((1,1),(0,0))).astype(np.int8),axis=0)


def _missing_middle(edge, expected):
    # Three strong marks with one *double* gap contradict a four-stripe
    # template. Do not treat unreadable columns alone as a contradiction.
    if edge is None:
        return False
    counts = np.count_nonzero(edge,axis=0)
    ids = np.flatnonzero(counts==6)
    if len(ids)<4 or np.count_nonzero(counts==8)>=3:
        return False
    runs = np.nonzero(edge[:,ids].T)[1].reshape(-1,3,2)
    gaps = np.sort(np.diff(runs.mean(axis=2),axis=1),axis=1)
    agree = np.all(np.abs(gaps/(expected/3)-[1.,2.])<.23,axis=1)
    return bool(np.any(np.diff(ids[agree],n=1)==1) and agree.sum()>=4)


def band_span(image, center, height):
    """Median first-to-last stripe spacing in native pixels."""
    edge = _band_edges(image,center,height)
    if edge is None:
        return None
    dy = round(.36*height)
    ids = np.flatnonzero(np.count_nonzero(edge,axis=0)==8)
    if len(ids)<3:
        return None
    runs = np.nonzero(edge[:,ids].T)[1].reshape(-1,4,2)
    widths = runs[:,:,1]-runs[:,:,0]
    centers = runs.mean(axis=2)
    gaps = np.diff(centers,axis=1)
    spans = centers[:,-1]-centers[:,0]
    good = ((spans>.255*height)&(spans<.405*height)
            &(np.ptp(gaps,axis=1)<.037*height)
            &(widths.min(axis=1)>=.012*height)&(widths.max(axis=1)<.12*height)
            &(np.abs(centers.mean(axis=1)-dy)<.18*height))
    if good.sum()<3 or np.ptp(spans[good])>.045*height:
        return None
    valid = np.zeros(edge.shape[1],bool)
    valid[ids[good]] = True
    if not np.any(valid[:-2]&valid[1:-1]&valid[2:]):
        return None
    return float(np.median(spans[good]))


def supported(image, center, height, ref, unit):
    """Check both ends and flanks against the immutable yellow silhouette."""
    x,y = center
    s = height/unit
    u,v = ref.u,ref.v
    if min(x,1919-x)<u*s or min(y,1079-y)<v*s:
        return False
    transform = np.array([[s,0,x-u*s],[0,s,y-v*s]])
    tile = cv.warpAffine(image,transform,(2*u+1,2*v+1),
                         flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    b,g,r = tile.astype(np.int16).transpose(2,0,1)
    yellow = (np.minimum(r,g)-b>20)&(g>60)
    old = ref.target[:,:,0]>.25
    if np.sum(old&yellow)<.60*np.sum(old|yellow):
        return False
    # Require support near the original ends even if a truncated outline
    # alone looks like a smaller copy. A missing side must not change scale.
    a,flank = round(.34*v),round(.6*u)
    for part in (np.s_[:a,:],np.s_[-a:,:],np.s_[a:-a,:flank],np.s_[a:-a,-flank:]):
        mask = old[part]
        if mask.sum()<6 or yellow[part][mask].mean()<.58:
            return False
    # A straight cut on one side can move a bounding-box center even
    # when most of the flank remains. Check the outer columns as well.
    columns = np.flatnonzero(old.sum(axis=0)>=.12*unit)
    if len(columns)<8:
        return False
    for edge in (columns[:4],columns[-4:]):
        if yellow[:,edge][old[:,edge]].mean()<.22:
            return False
    return True


class ScaleTrack:
    def __init__(self,image,seed):
        self.initial = seed.h
        self.span = band_span(image,(seed.x,seed.y),seed.h)
        self.recent = deque(maxlen=4)
        self.last_span = None

    def proposal(self,image,anchor,previous):
        """Additional template scale, never a substitute for a match."""
        if self.span is None or not self.recent:
            return None
        span = band_span(image,anchor,previous)
        if span is None:
            return None
        height = round(self.initial*span/self.span)
        if .90<=height/previous<=1.11:
            return height
        return None

    def accept(self,image,center,height,ref,unit):
        """Commit only validated sizes. Return the first reason for rejection."""
        ratio = height/self.initial
        prev = self.recent[-1] if self.recent else None
        if prev is not None and not .90<=height/prev<=1.11:
            return "全高の急変"
        if .70<=ratio<=1.45 and (prev is None or .70<=prev/self.initial<=1.45):
            if prev is not None and self.span is not None and _missing_middle(
                    _band_edges(image,center,height),ratio*self.span):
                return "縞の間隔が不一致"
            self.recent.append(height)
            self.last_span = None
            return ""
        if not (.49<=ratio<=2.05 and 60<=height<=460):
            return "全高の範囲外"
        if len(self.recent)<3 or self.span is None:
            return "全高の履歴または初期の縞が不足"
        # A reversal can change sign in one frame. Limit the size of that
        # change, while allowing smooth growth to continue at speed.
        history = list(self.recent)
        changes = [b/a-1 for a,b in zip(history,history[1:])]
        recent = median(changes)
        step = height/prev-1
        if abs(step)>abs(recent)+.075 or (step*recent<0 and abs(step)>.085):
            return "全高の変化が不連続"
        span = band_span(image,center,height)
        if span is None or abs(span-ratio*self.span)>max(2.5,.055*ratio*self.span):
            return "全高と縞の間隔が不一致"
        # A best-fit template can lag a sudden jump by a whole scale bin.
        # Compare native stripe measurements too, allowing one pixel of noise.
        if self.last_span is not None and not .90*self.last_span-1<=span<=1.11*self.last_span+1:
            return "縞の間隔の急変"
        if not supported(image,center,height,ref,unit):
            return "拡縮時の外形不一致"
        self.last_span = span
        self.recent.append(height)
        return ""
