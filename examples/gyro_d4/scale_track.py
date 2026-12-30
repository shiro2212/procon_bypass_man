"""Local scale evidence for one selected balloon. Never propose a new center."""
from collections import deque
from statistics import median

import cv2 as cv
import numpy as np


SCALE_STEP = .045
_COLUMNS = np.linspace(-.23,.23,23)


def _band_edges(image, center, height, core=False):
    """Vertical edges of dark marks enclosed by yellow.

    Sample several columns because the dark bars can be offset from the
    center. Keep only four enclosed runs with similar spacing. Ignore ends
    touching the background. Require a consistent group of adjacent columns.
    """
    x,y = map(round,center)
    dy = round(.36*height)
    cols = x+np.rint(_COLUMNS*height).astype(int)
    if y<dy or y+dy>=1080 or cols[0]<0 or cols[-1]>=1920:
        return None
    b,g,r = image[y-dy:y+round(.26*height)+1,cols].astype(np.int16).transpose(2,0,1)
    yellow = (np.minimum(r,g)-b>20)&(g>60)
    inner = np.maximum.accumulate(yellow,axis=0) & np.maximum.accumulate(yellow[::-1],axis=0)[::-1]
    dark = inner & ~yellow & (g<90) & (r<110) & (b<155)
    if core:
        # Reflections on the rim of a stripe can form extra thin runs.
        dark &= (g<58)&(r<75)
    padded = np.zeros((len(dark)+2,dark.shape[1]),np.int8)
    padded[1:-1] = dark
    return padded[1:]-padded[:-1]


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


def band_span(image, center, height, core=False):
    """Median first-to-last stripe spacing in native pixels."""
    edge = _band_edges(image,center,height,core)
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


def supported(image, center, height, ref, unit, split=False):
    """Check both ends and flanks against the immutable yellow silhouette."""
    x,y = center
    s = height/unit
    u,v = ref.u,ref.v
    if min(x,1919-x)<u*s or min(y,1079-y)<v*s:
        return False
    transform = np.array([[s,0,x-u*s],[0,s,y-v*s]])
    tile = cv.warpAffine(image,transform,(2*u+1,2*v+1),
                         flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    b,g,r = cv.split(tile.astype(np.int16))
    yellow = (np.minimum(r,g)-b>20)&(g>60)
    old = ref.target[:,:,0]>.25
    a,flank = round(.34*v),round(.6*u)
    if split:
        # Check the silhouette independently of the measured stripe offsets.
        # The unfilled masks have already been compared at the template peak.
        kernel = np.ones((9,1),np.uint8)
        yellow[-a:] |= ((r>85)&(g>52)&(r>b+8))[-a:]
        old = cv.morphologyEx(old.astype(np.uint8),cv.MORPH_CLOSE,kernel).astype(bool)
        yellow = cv.morphologyEx(yellow.astype(np.uint8),cv.MORPH_CLOSE,kernel).astype(bool)
    if np.sum(old&yellow)<.60*np.sum(old|yellow):
        return False
    # Require support near the original ends even if a truncated outline
    # alone looks like a smaller copy. A missing side must not change scale.
    for part in (np.s_[:a,:],np.s_[-a:,:],np.s_[a:-a,:flank],np.s_[a:-a,-flank:]):
        mask = old[part]
        if mask.sum()<6 or yellow[part][mask].mean()<.58:
            return False
    # A straight cut on one side can move a bounding-box center even
    # when most of the flank remains. Check the outer columns as well.
    if split:
        # Allow one normalized column of lateral motion at the tips of the fins.
        lateral = np.ones((1,3),np.uint8)
        yellow = cv.dilate(yellow.astype(np.uint8),lateral).astype(bool)
        # A warm wall can pass the permissive color test across an entire
        # missing side. Require some saturated pixels at both original fins.
        strong = ((np.minimum(r,g)-b>40)&(g>60)).astype(np.uint8)
        strong = cv.dilate(strong,lateral)
    columns = np.flatnonzero(old.sum(axis=0)>=.12*unit)
    if len(columns)<8:
        return False
    for edge in (columns[:4],columns[-4:]):
        mask = old[:,edge]
        if yellow[:,edge][mask].mean()<.22 or (split and strong[:,edge][mask].mean()<.10):
            return False
    return True


class ScaleTrack:
    def __init__(self,image,seed):
        self.initial = seed.h
        self.span = band_span(image,(seed.x,seed.y),seed.h)
        self.recent = deque(maxlen=4)
        self.last_span = None
        self.split = False
        self.core_span = None
        self.core_history = deque(maxlen=2)

    def calibrate_split(self,image,center):
        self.core_span = band_span(image,center,self.initial,core=True)

    def fast_split(self,image,anchor):
        """Require two steps in one direction spanning a full template scale step."""
        if self.split:
            return True
        if self.core_span is None or len(self.core_history)<2:
            return False
        a,b = self.core_history
        if a is None or b is None:
            return False
        c = band_span(image,anchor,self.recent[-1],core=True)
        return (c is not None and (a<b<c or a>b>c)
                and abs(c/a-1)>=SCALE_STEP)

    def proposal(self,image,anchor,previous,split=False):
        """Additional template scale, never a substitute for a match."""
        base = self.core_span if split else self.span
        if base is None or not self.recent:
            return None
        span = band_span(image,anchor,previous,split)
        if span is None:
            return None
        height = round(self.initial*span/base)
        if .90<=height/previous<=1.11:
            return height
        return None

    def _record(self,image,center,height,span=None,split=False):
        # Keep adjacent observations even during a slow excursion beyond
        # the ordinary scale range. An unreadable profile breaks the run.
        if self.core_span is not None and not split:
            self.core_history.append(band_span(image,center,height,core=True))
        self.split = split
        self.last_span = span
        self.recent.append(height)

    def accept(self,image,center,height,ref,unit,split=False):
        """Commit only validated sizes. Return the first reason for rejection."""
        ratio = height/self.initial
        prev = self.recent[-1] if self.recent else None
        if prev is not None and not .90<=height/prev<=1.11:
            return "全高の急変"
        if not split and .70<=ratio<=1.45 and (prev is None or .70<=prev/self.initial<=1.45):
            if prev is not None and self.span is not None and _missing_middle(
                    _band_edges(image,center,height),ratio*self.span):
                return "縞の間隔が不一致"
            self._record(image,center,height)
            return ""
        if not (.49<=ratio<=2.05 and 60<=height<=460):
            return "全高の範囲外"
        base = self.core_span if split else self.span
        # A measured split can start with no history, but cannot leave
        # the ordinary range before three accepted observations.
        if base is None or (len(self.recent)<3 and not (split and .70<=ratio<=1.45)):
            return "全高の履歴または初期の縞が不足"
        # A reversal can change sign in one frame. Limit the size of that
        # change, while allowing smooth growth to continue at speed.
        history = list(self.recent)
        changes = [b/a-1 for a,b in zip(history,history[1:])]
        if changes:
            recent = median(changes)
            step = height/prev-1
            if abs(step)>abs(recent)+.075 or (step*recent<0 and abs(step)>.085):
                return "全高の変化が不連続"
        span = band_span(image,center,height,split)
        if span is None or abs(span-ratio*base)>max(2.5,.055*ratio*base):
            return "全高と縞の間隔が不一致"
        # A best-fit template can lag a sudden jump by a whole scale bin.
        # Compare native stripe measurements too, allowing one pixel of noise.
        prior = self.core_history[-1] if split and not self.split else self.last_span
        if prior is not None and not .90*prior-1<=span<=1.11*prior+1:
            return "縞の間隔の急変"
        if not supported(image,center,height,ref,unit,split):
            return "拡縮時の外形不一致"
        self._record(image,center,height,span,split)
        return ""
