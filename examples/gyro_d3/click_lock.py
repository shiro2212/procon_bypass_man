"""One explicit mouse selection. Never acquire a different target mid-press."""
from collections import deque
from dataclasses import asdict, dataclass
from math import hypot, isfinite
from statistics import median
from typing import Optional

import cv2 as cv
import numpy as np

from balloon import detect
from geometry import align, bounded
from cover import HeldView
from selection import Detection, Selector
from click_plan import click_target, center_score
from point_control import EVAL_START, EVAL_END, RADIUS


@dataclass(frozen=True)
class Candidate:
    box: Detection
    state: str
    command_target: tuple = ()
    original: Optional[Detection] = None


def same_axes(first, second):
    """Never add a new axis or reverse the input based on the edge fit."""
    return bool(first and second and len(first)==len(second)==2
                and all(a == b == 0 or a*b > 0 for a,b in zip(first,second)))


def _fit(image, box):
    return bounded(box, align(image, box))


def find(frame):
    if frame.shape != (1080,1920,3):
        raise ValueError("D3には1920×1080のカラー映像が必要です。")
    return detect(frame, refine=True, central=True)


def around(anchor, boxes):
    return [b for b in boxes if Selector._near(anchor,b)]


class History:
    """Independently confirm every displayed box, without a nearest-box default."""
    def __init__(self, *, edges=False):
        self.edges = edges
        self.items = deque(maxlen=5)
        self.sample = None
        self.repeat = 0

    def feed(self, pts, image):
        boxes = find(image)
        pixels = image[120:960:13,80:1840:17,1].tobytes()
        self.repeat = self.repeat+1 if self.sample == pixels else 0
        self.sample = pixels
        if (not isfinite(pts) or pts<0 or self.repeat >= 2 or
                (self.items and not .009 <= pts-self.items[-1][0] <= .026)):
            self.items.clear()
            return []
        # The base detector alone decides identity. Only fit near the
        # selectable region. A missing frame never counts as a confirmation.
        fits = {b:_fit(image,b) for b in boxes if self.edges
                and abs(b.x-960)<=72 and abs(b.y-540)<=50}
        self.items.append((pts,boxes,fits))
        return [self._classify(b) for b in boxes]

    def _classify(self, b):
        check = Selector()
        edge = Selector() if self.edges else None
        for pts, boxes, fits in self.items:
            matches = around(b,boxes)
            if len(matches)!=1:
                return Candidate(b,"WAIT")
            result = check.update(pts,matches)
            if edge:
                fit = fits.get(matches[0])
                verified = edge.update(pts,[fit] if fit else [])
        if result.state != "locked":
            return Candidate(b,"WAIT")
        center = result.target
        try:
            target = click_target(center.x-960,center.y-540)
        except ValueError:
            return Candidate(center,"RANGE")
        if not target:
            return Candidate(center,"CENTER")
        if not edge:
            return Candidate(center,"PICK",target)
        if verified.state != "locked":
            return Candidate(center,"WAIT")
        q = verified.target
        if hypot(q.x-center.x,q.y-center.y)>4.000001:
            return Candidate(center,"WAIT")
        try:
            adjusted = click_target(q.x-960,q.y-540)
        except ValueError:
            return Candidate(center,"RANGE")
        if not same_axes(target,adjusted):
            return Candidate(center,"RANGE")
        return Candidate(q,"PICK",adjusted,center)


def choose(candidates, mouse):
    if mouse is None:
        return None
    x,y = mouse
    def hit(b):
        return abs(x-b.x)<=b.w/2 and abs(y-b.y)<=b.h/2
    inside = [c for c in candidates if hit(c.box) or hit(c.original or c.box)]
    if len(inside)==1:
        c = inside[0]
        if c.state=="PICK" and hit(c.box) and hit(c.original or c.box):
            return c


def _patch(frame, x, y, rx, ry):
    cx, cy = round(x), round(y)
    return frame[cy-ry:cy+ry+1,cx-rx:cx+rx+1]


class Rim:
    """Post-release diagnostic only. No D2 motion estimate selects the peak.

    Search a small region about the *screen center*. Ignore a 24px disk
    around the reticle for every possible alignment and in the click view.
    Require a sharp, unique, interior correlation peak. Never issue a trim
    or count a hit based on these estimates.
    """
    span = 10

    def __init__(self, image, box):
        self.rx, self.ry = round(.46*box.w), round(.48*box.h)
        self.samples = deque(maxlen=64)
        self.fraction = box.x-round(box.x),box.y-round(box.y)
        ref = _patch(image,box.x,box.y,self.rx,self.ry)[:,:,1].astype(np.float32)
        y,x = np.ogrid[-self.ry:self.ry+1,-self.rx:self.rx+1]
        mask = ((x+round(box.x)-960)**2+(y+round(box.y)-540)**2 > 24**2)
        mask &= np.maximum(abs(x)-self.span,0)**2+np.maximum(abs(y)-self.span,0)**2 > 24**2
        self.valid = (min(np.count_nonzero(mask & half) for half in (y<0,y>0))>=250
                      and ref[mask].std()>=12)
        if self.valid:
            self.mask = mask.astype(np.float32)
            self.mean_free = (ref-ref[mask].mean())*self.mask
            self.energy = np.sum(self.mean_free**2)
            self.count = int(mask.sum())

    def keep(self, t, image):
        if self.valid:
            crop = _patch(image,960,540,self.rx+self.span,self.ry+self.span)
            self.samples.append((t,crop[:,:,1].copy()))

    def locate(self, image):
        if not self.valid:
            return
        a = image.astype(np.float32)
        dot = cv.matchTemplate(a,self.mean_free,cv.TM_CCORR)
        total = cv.matchTemplate(a,self.mask,cv.TM_CCORR)
        ss = cv.matchTemplate(a*a,self.mask,cv.TM_CCORR)
        variance = ss-total**2/self.count
        corr = dot/np.sqrt(np.maximum(1.,variance)*self.energy)
        corr[variance<self.count*12**2] = -1
        _,peak,_,(x,y) = cv.minMaxLoc(corr)
        k = self.span
        if peak<.84 or max(abs(x-k),abs(y-k))==k:
            return
        corr[max(0,y-3):y+4,max(0,x-3):x+4] = -1
        if np.max(corr) > peak-.05:
            return
        return x-k+self.fraction[0],y-k+self.fraction[1]

    def summarize(self, first):
        rows = [self.locate(img) for t,img in self.samples if EVAL_START<=t-first<=EVAL_END]
        usable = [row for row in rows if row]
        if len(usable)<10 or len(usable)*5<4*len(rows):
            return None
        x,y = map(median,zip(*usable))
        if any(hypot(u-x,v-y)>2.5 for u,v in usable):
            return None
        return dict(dx=x,dy=y,error=hypot(x,y),matched=len(usable),total=len(rows))


class Lock:
    """Keep the original identity. Only D2's measured background motion predicts it."""
    def __init__(self, candidate, click, reference, source):
        a = self.anchor = candidate.box
        if (candidate.state!="PICK" or not candidate.command_target or
                candidate.command_target!=click_target(a.x-960,a.y-540)):
            raise ValueError("未確定のバルーンです。")
        self.raw = candidate.original
        if self.raw:
            base = click_target(self.raw.x-960,self.raw.y-540)
            if (not same_axes(base,candidate.command_target)
                    or hypot(a.x-self.raw.x,a.y-self.raw.y)>4.000001):
                raise ValueError("輪郭の中心と元の候補が一致しません。")
        self.source = source
        self.rim = Rim(reference,a)
        self.held_view = HeldView(reference,a)
        self.samples = []
        self.click = click
        self.candidate = candidate
        # Only a verifier for central reticle occlusion after the press.
        # Never search for a fresh target using this patch.
        self.rx, self.ry = round(a.w*.45),round(a.h*.39)
        self.reference = _patch(reference,a.x,a.y,self.rx,self.ry).copy()
        yy, xx = np.ogrid[-self.ry:self.ry+1,-self.rx:self.rx+1]
        self.yy, self.xx = yy, xx
        self.clear = (xx+round(a.x)-960)**2+(yy+round(a.y)-540)**2 > 24**2

    def _visible(self, image, x, y):
        # Require visible texture on both sides of the reticle, matched to
        # the original pixels at one projected location. No sliding search.
        if hypot(x-960,y-540)>32:
            return False
        current = _patch(image,x,y,self.rx,self.ry)
        clean = self.clear & ((self.xx+round(x)-960)**2+(self.yy+round(y)-540)**2 > 24**2)
        ref = self.reference
        for region in (self.yy<0,self.yy>0):
            mask = clean & region
            if np.count_nonzero(mask)<250:
                return False
            a = ref[mask].astype(np.float32)
            b = current[mask].astype(np.float32)
            yellow = np.minimum(b[:,1],b[:,2])-b[:,0]
            if (np.mean(yellow>19)<.32 or np.mean(np.abs(a-b))>15
                    or min(a[:,1].std(),b[:,1].std())<12):
                return False
            u,v = a[:,1]-a[:,1].mean(),b[:,1]-b[:,1].mean()
            if np.dot(u,v) < .78*np.linalg.norm(u)*np.linalg.norm(v):
                return False
        return True

    def __call__(self, frame, pos, label, pulse):
        image = self.source.bgr_for(frame.received)
        if label == "HOLD":
            self.rim.keep(frame.received,image)
            self.held_view.keep(frame.received,image)
        a = self.anchor
        # Reproject using the current measurement relative to the clicked
        # scene. No issued delta is subtracted a second time.
        x,y = a.x-pos[0],a.y-pos[1]
        raw = self.raw or a
        ux,uy = raw.x-pos[0],raw.y-pos[1]
        boxes = find(image)
        matches = around(Detection(ux,uy,a.w,a.h,a.score),boxes)
        if self.raw and matches != around(Detection(x,y,a.w,a.h,a.score),boxes):
            raise ValueError("輪郭補正前後で候補が変わりました。")
        if len(matches)>1:
            raise ValueError("選択したバルーンの候補が重なりました。")
        if not matches:
            if not pulse and label in ("HOLD","RELEASE") and self._visible(image,x,y):
                self.samples.append((frame.received,None,None))
                return
            raise ValueError("選択したバルーンを見失いました。")
        b = matches[0]
        limit = 2.5 if label in ("WAIT","PRESS") else 5.
        if (hypot(ux-b.x,uy-b.y)>limit or not .8<=b.h/a.h<=1.25 or not .8<=b.w/a.w<=1.25):
            raise ValueError("バルーンの位置・大きさが背景移動と一致しません。")
        if self.raw:
            b = _fit(image,b)
            if b is None:
                # A reticle can obscure one flank. Never use a missing fit
                # for a new pulse, a direct sighting, or a scoring upgrade.
                if not pulse and label in ("HOLD","RELEASE") and self._visible(image,x,y):
                    self.samples.append((frame.received,None,None))
                    return
                raise ValueError("輪郭が不明瞭、または元の中心とのずれが大きすぎます。")
            if hypot(x-b.x,y-b.y)>limit:
                raise ValueError("輪郭の中心が背景移動と一致しません。")
        self.samples.append((frame.received,b.x-960,b.y-540))

    def export(self):
        info = dict(mouse=self.click,box=asdict(self.anchor),observations=self.samples)
        if self.raw:
            info.update(estimator="bounded_edges",original=asdict(self.raw))
        return info


def assess(record, observation):
    """Require a clean D2 hold and direct balloon sightings for a D3 verdict."""
    if not record.get("complete"):
        return dict(state="ABORT")
    box = observation["box"]
    dx,dy = box["x"]-960,box["y"]-540
    try:
        bg = center_score(record,dx,dy)
    except ValueError:
        return dict(state="CHECK",reason="D2保持区間または書込が未確認")
    first = record["rows"][-1][1]["first"]
    hold = [r[0][1] for r in record["rows"] if EVAL_START<=r[0][1]-first<=EVAL_END]
    frames = [(t,x,y) for t,x,y in observation["observations"] if EVAL_START<=t-first<=EVAL_END]
    out = dict(state="CHECK",estimated_error=bg["error"],frames=len(hold),
               background=dict(dx=bg["dx"],dy=bg["dy"]))
    if [i[0] for i in frames]!=hold or len(hold)<12:
        return dict(out,reason="同時刻の映像が不足")
    sightings = [(x,y) for _,x,y in frames if x is not None and y is not None
                 and isfinite(x) and isfinite(y)]
    out["direct"] = len(sightings)
    if len(sightings)*5<4*len(hold):
        return dict(out,reason="照準との重なり等で中心の再検出が不足")
    x,y = map(median,zip(*sightings))
    gap = hypot(x,y)
    inside = sum(hypot(u,v)<=RADIUS for u,v in sightings)
    direct_hit = gap<=RADIUS and 5*inside>=4*len(hold)
    out.update(error=gap,dx=x,dy=y,inside=inside)
    if hypot(x-bg["dx"],y-bg["dy"])>3 or direct_hit!=bg["hit"]:
        return dict(out,reason="中心の再検出と背景推定が不一致")
    return dict(out,state="INSIDE" if direct_hit else "OUTSIDE")
