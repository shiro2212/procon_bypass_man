"""D5 decision loop. All units are native 1080p pixels and monotonic seconds."""
from collections import deque
from dataclasses import replace
from math import isfinite
from statistics import median
from time import monotonic

from preview_track import Click, Preview, View
from practice import verify_clipped, verify_slim, verify_torso


def horizontal(view):
    """No integral or blind reversal. Allow at most six pixels of lead."""
    x = view.center[0]
    error = x-960
    if not isfinite(error) or abs(error)<=5 or view.prediction is None or view.caution:
        return 0
    future = view.prediction[0]
    if not isfinite(future) or error*(future-960)<=0:
        return 0
    aim = error+max(-6,min(6,future-x))
    if abs(aim)<9:
        return 0
    # Require a margin on BOTH sides of the 100 ms prediction. Back
    # down before reaching the center even with unobserved input in flight.
    margin = min(abs(error),abs(future-960))
    strength = 60 if margin>=48 else 40 if margin>=24 else 20
    return -strength if error>0 else strength


class Motion:
    """Require horizontal motion relative to measured background before granting."""
    def __init__(self):
        self.prev = None
        self.steps = deque(maxlen=12)
        self.moving = None
        self.direction = 0
        self.relative = deque(maxlen=5)

    def update(self,view):
        if self.prev is not None:
            step = ordinary = None
            if view.flow is not None:
                dx,dy = view.flow
                if abs(dx)<=24 and abs(dy)<=8:
                    step = view.center[0]-self.prev-dx
                    if abs(dx)<=4 and abs(dy)<=4:
                        ordinary = step
            self.relative.append(step)
            self.steps.append(ordinary)
        self.prev = view.center[0]
        valid = [v for v in list(self.steps)[-5:] if v is not None]
        if len(self.steps)>=5 and len(valid)>=4:
            speed = median(valid)
            if .8<=abs(speed)<=16 and sum(v*speed>0 for v in valid)>=4:
                self.moving = view.frame.pts
                self.direction = 1 if speed>0 else -1
        # A slow target can advance in alternating one-pixel and zero-pixel
        # steps. Require sustained relative travel in both halves, not jitter.
        if len(self.steps)==12 and None not in self.steps:
            steps = list(self.steps)
            if max(map(abs,steps))<=2:
                a,b = sum(steps[:6]),sum(steps[6:])
                if min(abs(a),abs(b))>=2 and a*b>0 and abs(a+b)>=5:
                    self.moving = view.frame.pts
                    self.direction = 1 if a>0 else -1
        return self.moving is not None and 0<=view.frame.pts-self.moving<=.25

    def checking_pan(self,pts):
        # Continue optical verification at ZERO output for at most 200 ms
        # beyond the normal evidence window. Require every measured step
        # to agree with the last confirmed motion. Never renew evidence here.
        if (self.moving is None or not .25<pts-self.moving<=.45
                or len(self.relative)!=5 or None in self.relative):
            return False
        signed = [v*self.direction for v in self.relative]
        return (None in list(self.steps)[-5:] and min(signed)>=.8 and max(signed)<=16
                and max(signed)-min(signed)<=2)


class Trial:
    """One physical hold spanning a displayed Shift-click. No auto-restart."""
    def __init__(self,practice,link,match_pool=None,clock=monotonic):
        self.practice,self.link,self.clock = practice,link,clock
        self.preview = Preview(clock=clock,match_pool=match_pool,allow_purple=False,
                               verify_clipped=verify_clipped,verify_slim=verify_slim,
                               torso_check=verify_torso)
        self.index = 0
        self.reset()

    def reset(self):
        if self.preview.prefetch is not None:
            self.preview.prefetch.clear()
        self.preview.clear()
        self.preview.previous = None  # no continuity across stopped sessions
        self.motion = Motion()
        self.start = self.granted = self.clicked_at = None
        self.delta = 0
        self.held = False
        self.rejection = ""

    def stop(self,frame,reason):
        self.reset()
        return View(frame,"STOP",reason=reason)

    def step(self,frame,click=None,*,healthy=lambda: True):
        self.link.poll()
        if not self.preview.tracking and click is None:
            self.link.idle()
        if not self.practice.lobby(frame.image):
            return self.stop(frame,"LOBBY")
        if click is not None:
            click = Click(*click)
            if not click.snap or self.preview.tracking:
                return self.stop(frame,"SELECT")
            # The displayed image necessarily arrived before the mouse event.
            # Use its receipt as a conservative cutoff, never the later moment
            # when the worker processes the click or confirms motion.
            selected = next((f for f in self.preview.history if f.index==click.index),None)
            if click.index==frame.index:
                selected = frame
            if selected is None or selected.received is None:
                return self.stop(frame,"STALE")
            self.clicked_at = selected.received
        view = self.preview.feed(frame,click)
        if click is not None and self.preview.prefetch is not None:
            self.preview.prefetch.clear()
        if view.status!="TRACKING":
            if view.status=="READY":
                return view
            result = self.stop(frame,view.status)
            if view.status=="REJECTED":
                self.rejection = view.reason
            return result
        if self.clicked_at is None:
            return self.stop(frame,"SELECT")
        if self.start is None:
            self.index += 1
            self.start = frame.pts
        x,y = view.center
        # Never widen the initial selection. Only a confirmed, continuously
        # tracked hold may follow the same body past the acquisition window.
        radius = 480 if self.held else 320
        if (not abs(x-960)<=radius or not 160<=y<=920
                or not self.practice.yellow(frame.image,view.center,view.height)):
            return self.stop(frame,"TARGET")
        moving = self.motion.update(view)
        if self.granted is None and (not moving or view.prediction is None):
            if frame.pts-self.start>1.5:
                return self.stop(frame,"MOTION")
            return replace(view,status="CHECK")
        if view.prediction is None or (not moving and not (
                self.held and self.motion.checking_pan(frame.pts))):
            return self.stop(frame,"MOTION")
        if self.granted is None:
            self.granted = frame.pts
        if frame.pts-self.granted>=3:
            return self.stop(frame,"LIMIT")
        if (frame.received is None or not 0<=frame.received-frame.pts<=.025
                or not 0<=self.clock()-frame.received<=.035 or not healthy()):
            return self.stop(frame,"STALE")
        self.delta = horizontal(view) if moving else 0
        phase = self.link.grant(self.index,frame.received,self.delta,clicked_at=self.clicked_at)
        if phase=="stop":
            return self.stop(frame,self.link.stop_reason)
        self.held = phase=="hold"
        return replace(view,status="VERIFY" if not moving else {"wait":"ARMING","hold":"HELD"}[phase])
