"""Offline D5. Resolve stripe sampling ambiguity on an existing YOLO/D4 track."""
from math import dist, hypot, isfinite
from time import monotonic

import cv2 as cv
import numpy as np

import balloon_track
from appearance import _components
from outline import _center


def _patch(image,center,height):
    # The normalized torso stays at the same coordinates as the body changes size.
    x,y = center
    scale = height/80
    m = np.array([[scale,0,x-32*scale],[0,scale,y-40*scale]])
    crop = cv.warpAffine(image,m,(64,80),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    return cv.cvtColor(crop,cv.COLOR_BGR2GRAY)


def _alignment(a,b):
    # Match just the interior, away from the background and the swinging fins.
    scores = cv.matchTemplate(a,b[14:60,18:46],cv.TM_CCOEFF_NORMED)
    _,score,_,(x,y) = cv.minMaxLoc(scores)
    return score,x-18,y-14


def _consistent(origin,previous,current):
    # Use the original as well as the last good observation. Never update a
    # position from this search or chase a similar object elsewhere.
    base,u,v = _alignment(origin,current)
    f,x,y = _alignment(current,previous)
    b,i,j = _alignment(previous,current)
    return (base>=.75 and hypot(u,v)<=4 and min(f,b)>=.8
            and max(hypot(x,y),hypot(i,j))<=3 and hypot(x+i,y+j)<=1.5)


def _same_body(image,center,height,previous):
    if (not all(map(isfinite,(*center,height))) or not 60<=height<120
            or abs(previous.height-height)>.08*previous.height
            or dist(center,previous.center)>.20*previous.height):
        return False
    bodies = list(_components(image,center,None))
    if len(bodies)!=1:
        return False
    axis = _center(bodies[0])
    return (axis is not None and dist(axis,center)<=.05*height
            and abs(bodies[0][1]-height)<=.05*height)


class _CheckedPractice:
    """Delegate every normal check. Only the final per-frame color test can retry."""
    def __init__(self,practice,clock):
        self.original = practice
        self.clock = clock
        self.events = []
        self.clear()

    def clear(self):
        self.previous = self.origin = self.pending = None

    def lobby(self,image):
        return self.original.lobby(image)

    def yellow(self,image,center,height):
        if self.original.yellow(image,center,height):
            return True
        current = self.pending
        prev = self.previous
        if (current is None or current.image is not image or prev is None
                or current.index!=prev.frame.index+1 or current.received is None
                or not 0<=self.clock()-current.received<=.035
                or not _same_body(image,center,height,prev)):
            return False
        # The fixed 80 px resampling can collapse narrow dark bands. Require
        # the *same* four-stripe test at both vertical half-pixel phases.
        # Neither changes the measured position, scale, motion or prediction.
        x,y = center
        if not all(self.original.yellow(image,(x,y+offset),height) for offset in (-.5,.5)):
            return False
        last = _patch(prev.frame.image,prev.center,prev.height)
        if not _consistent(self.origin,last,_patch(image,center,height)):
            return False
        if not 0<=self.clock()-current.received<=.035:
            return False
        self.events.append(dict(frame=current.index,kind="stripe_confirmation"))
        return True


class _Replay(balloon_track._Replay):
    def __init__(self,practice,pool,detector,clock):
        self.guard = _CheckedPractice(practice,clock)
        self.events = self.guard.events
        super().__init__(self.guard,pool,detector,clock)

    def reset(self):
        self.guard.clear()
        super().reset()

    def step(self,frame,click=None,*,healthy=lambda: True):
        guard = self.guard
        if click is not None:
            guard.clear()
            self.events.clear()
        # An ordinary D4 click, a rejected selection or a terminated track
        # can never acquire eligibility from a later frame.
        if click is None and self.used_yolo and self.preview.tracking:
            guard.pending = frame
        try:
            view = super().step(frame,click,healthy=healthy)
        finally:
            guard.pending = None
        if self.used_yolo and view.center is not None and self.preview.tracking:
            if click is not None:
                guard.origin = _patch(frame.image,view.center,view.height)
            if guard.origin is not None:
                guard.previous = view
        else:
            guard.clear()
        return view


def create_trial(practice,pool,detector,*,clock=monotonic):
    """Same simulation, movement requirements, 35 ms grant and terminal stops."""
    return _Replay(practice,pool,detector,clock)
