"""Paced recording trials only. No game inputs, camera or transport."""
from collections import deque
from math import dist
from time import monotonic

import balloon_fast
from balloon_lock import _consistent, _patch
from balloon_motion import accelerated
from balloon_track import _slim
from control import Motion
from practice import verify_slim


class _PanMotion(Motion):
    """Prove sustained travel during a pan that started on a steady view."""
    def __init__(self,events):
        super().__init__()
        self.events = events
        self.window = deque(maxlen=10)
        self.last = self.proof = None
        self.sign = 0
        self.verify_at = None

    def _measure(self,view):
        last,self.last = self.last,view
        if (last is None or view.flow is None or view.frame.index!=last.frame.index+1
                or not .009<=view.frame.pts-last.frame.pts<=.026
                or not 60<=view.height<120 or not 60<=last.height<120
                or not abs(view.height-last.height)<=.05*last.height):
            return None
        dx,dy = view.flow
        u = view.center[0]-last.center[0]-dx
        v = view.center[1]-last.center[1]-dy
        if not (abs(dx)<=24 and abs(dy)<=12 and 2<=abs(u)<=8 and abs(v)<=3):
            return None
        return u,abs(dx)<=4 and abs(dy)<=4,abs(dy)<=8

    def update(self,view):
        self.verify_at = None
        regular = super().update(view)
        if self.moving is not None:
            # The ordinary track always wins. No extending its grace period.
            self.proof = None
            return regular
        step = self._measure(view)
        if step is None or (self.window and step[0]*self.window[-1][0]<0):
            self.window.clear()
        if step is None:
            return False
        self.window.append(step)
        if len(self.window)<self.window.maxlen:
            return False
        speeds,steady,usable = zip(*self.window)
        t = view.frame.pts
        if (max(speeds)-min(speeds)>3 or
                (self.proof is not None and
                 (not 0<=t-self.proof<=.25 or self.sign*step[0]<=0))):
            return False
        # Start only with three consecutive low-camera-motion measurements,
        # then a pan. Refresh only with another full consistent window.
        if usable[-1] and sum(usable)>=8 and (self.proof is not None or
                (all(steady[:3]) and not any(steady[3:]))):
            if self.proof is None:
                self.events.append(dict(frame=view.frame.index,kind="measured_pan"))
                self.sign = 1 if step[0]>0 else -1
            self.proof = t
        if self.proof is None:
            return False
        if not usable[-1]:
            # Trial permits this only on an established hold, with a zero
            # command and the same 35 ms and health checks as any other grant.
            self.verify_at = t
            return False
        return True

    def checking_pan(self,pts):
        return (self.verify_at is not None and pts==self.verify_at) or super().checking_pan(pts)


class _Replay(balloon_fast._Replay):
    def __init__(self,practice,pool,detector,clock):
        super().__init__(practice,pool,detector,clock)
        self.preview.verify_slim = self._verify

    def reset(self):
        super().reset()
        self.motion = _PanMotion(self.events)
        self.origin = self.previous = self.current = None

    def _verify(self,image,center,height):
        if verify_slim(image,center,height):
            return True
        # Only a single sparse component on an already established D4
        # track reaches this branch. Never modify click eligibility.
        f,prev = self.current,self.previous
        if (f is None or f.image is not image or prev is None or self.origin is None
                or f.index!=prev.frame.index+1 or f.received is None
                or not 0<=self.clock()-f.received<=.035
                or abs(height-prev.height)>.08*prev.height
                or dist(center,prev.center)>.20*prev.height or not _slim(image,center,height)):
            return False
        prior = _patch(prev.frame.image,prev.center,prev.height)
        if not _consistent(self.origin,prior,_patch(image,center,height)):
            return False
        if not 0<=self.clock()-f.received<=.035:
            return False
        self.events.append(dict(frame=f.index,kind="sparse_body"))
        return True

    def step(self,frame,click=None,*,healthy=lambda: True):
        if click is None and self.preview.tracking and not self.used_yolo:
            self.current = frame
        try:
            with accelerated():
                view = super().step(frame,click,healthy=healthy)
        finally:
            self.current = None
        if not self.used_yolo and view.center is not None and self.preview.tracking:
            if click is not None and 60<=view.height<120:
                self.origin = _patch(frame.image,view.center,view.height)
            if self.origin is not None:
                self.previous = view
        return view


def create_trial(practice,pool,detector,*,clock=monotonic):
    return _Replay(practice,pool,detector,clock)
