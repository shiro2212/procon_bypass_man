"""D5 decision loop. All units are native 1080p pixels and monotonic seconds."""
from collections import deque
from dataclasses import replace
from math import isfinite
from statistics import median
from time import monotonic

from preview_track import Click, Preview, View


def horizontal(view):
    """No integral or blind reversal. Allow at most six pixels of lead."""
    x = view.center[0]
    error = x-960
    if abs(error)<=5 or view.prediction is None or view.caution:
        return 0
    future = view.prediction[0]
    if not isfinite(future) or error*(future-960)<=0:
        return 0
    aim = error+max(-6,min(6,future-x))
    if abs(aim)<9:
        return 0
    return -20 if error>0 else 20


class Motion:
    """Require horizontal motion relative to measured background before granting."""
    def __init__(self):
        self.prev = None
        self.steps = deque(maxlen=12)
        self.moving = None

    def update(self,view):
        if self.prev is not None:
            step = None
            if view.flow is not None:
                dx,dy = view.flow
                if abs(dx)<=4 and abs(dy)<=4:
                    step = view.center[0]-self.prev-dx
            self.steps.append(step)
        self.prev = view.center[0]
        valid = [v for v in list(self.steps)[-5:] if v is not None]
        if len(self.steps)>=5 and len(valid)>=4:
            speed = median(valid)
            if .8<=abs(speed)<=16 and sum(v*speed>0 for v in valid)>=4:
                self.moving = view.frame.pts
        # A slow target can advance in alternating one-pixel and zero-pixel
        # steps. Require sustained relative travel in both halves, not jitter.
        if len(self.steps)==12 and None not in self.steps:
            steps = list(self.steps)
            if max(map(abs,steps))<=2:
                a,b = sum(steps[:6]),sum(steps[6:])
                if min(abs(a),abs(b))>=2 and a*b>0 and abs(a+b)>=5:
                    self.moving = view.frame.pts
        return self.moving is not None and 0<=view.frame.pts-self.moving<=.25


class Trial:
    """One physical hold spanning a displayed Shift-click. No auto-restart."""
    def __init__(self,practice,link,match_pool=None,clock=monotonic):
        self.practice,self.link,self.clock = practice,link,clock
        self.preview = Preview(clock=clock,match_pool=match_pool,allow_purple=False)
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

    def stop(self,frame,reason):
        self.reset()
        return View(frame,"STOP",reason=reason)

    def step(self,frame,click=None,*,healthy=lambda: True):
        self.link.poll()
        if not self.preview.tracking:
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
            return self.stop(frame,view.status)
        if self.clicked_at is None:
            return self.stop(frame,"SELECT")
        if self.start is None:
            self.index += 1
            self.start = frame.pts
        x,y = view.center
        if (not 640<=x<=1280 or not 160<=y<=920
                or not self.practice.yellow(frame.image,view.center,view.height)):
            return self.stop(frame,"TARGET")
        moving = self.motion.update(view)
        if self.granted is None and (not moving or view.prediction is None):
            if frame.pts-self.start>1.5:
                return self.stop(frame,"MOTION")
            return replace(view,status="CHECK")
        if not moving or view.prediction is None:
            return self.stop(frame,"MOTION")
        if self.granted is None:
            self.granted = frame.pts
        if frame.pts-self.granted>6:
            return self.stop(frame,"LIMIT")
        if (frame.received is None or not 0<=frame.received-frame.pts<=.025
                or not 0<=self.clock()-frame.received<=.035 or not healthy()):
            return self.stop(frame,"STALE")
        self.delta = horizontal(view)
        phase = self.link.grant(self.index,frame.received,self.delta,clicked_at=self.clicked_at)
        if phase=="stop":
            return self.stop(frame,self.link.stop_reason)
        return replace(view,status={"wait":"ARMING","hold":"HELD"}[phase])
