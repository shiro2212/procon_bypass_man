"""Bounded, image-only D4 work while waiting for a click. No controller state."""
from collections import deque
from concurrent.futures import TimeoutError
from threading import Lock

from follow import Seed, observe
from outline import snap_center
from preview_track import MAX_CLICK
from practice import verify_clipped, verify_slim, verify_torso


# At 60 Hz only the last few frames can still be selected. Retired jobs
# count against the cap until their worker has actually released the frame.
MAX_JOBS = 4
MAX_WAIT = .008


class _Candidate:
    """A private D4 iterator bound to one displayed frame and source pixel."""
    def __init__(self,point,matches):
        self.hover = point
        self.point = None
        self.matches = matches
        self.frames = []
        self.inbox = deque()
        self.hits = deque()
        self.rows = None
        self.job = None
        self.lock = Lock()
        self.running = self.retired = False

    def append(self,workers,frame):
        # One job per candidate, including during slow initialization.
        with self.lock:
            self.frames.append(frame)
            if not self.running:
                self.running = True
                self.job = workers.submit(self.compute)

    def cancel(self):
        with self.lock:
            self.retired = True

    def compute(self):
        try:
            while True:
                with self.lock:
                    if self.retired:
                        return False
                    if len(self.frames)==len(self.hits):
                        self.running = False
                        return True
                    f = self.frames[len(self.hits)]
                if self.rows is None:
                    # The click consumer independently recomputes this center.
                    self.point = snap_center(f.image,self.hover,torso_check=verify_torso)
                    self.rows = observe(iter(self.inbox.popleft,None),f.index,Seed(*self.point),
                                        match_pool=self.matches,verify_clipped=verify_clipped,
                                        verify_slim=verify_slim)
                self.inbox.append((f.pts,f.image))
                row = next(self.rows)
                if row.stop:
                    return False
                self.hits.append(row)
        except ValueError:
            # Re-evaluate a rejected initialization on an actual click.
            return False

    def feed(self,images):
        # Consume the same samples as observe(). Forecast, motion and every
        # permission check are performed only by the click consumer.
        try:
            for sample in images:
                if self.hits:
                    yield self.hits.popleft()
                else:
                    self.inbox.append(sample)
                    yield next(self.rows)
        finally:
            self.frames.clear()
            self.rows.close()


class Prefetch:
    """Only reuse an identical corrected center on the same displayed frame.

    The workers must be separate from D4's match pool. A discarded worker
    can finish its private computation but can no longer publish any result.
    """
    def __init__(self,workers,matches):
        if workers is matches:
            raise ValueError("Separate executors required")
        self.workers,self.matches = workers,matches
        self.entries = []
        self.pending = set()

    def clear(self):
        for item in self.entries:
            item.cancel()
        self.entries.clear()

    def ready(self,frame,hover):
        if hover is None or not (640<=hover[0]<=1280 and 160<=hover[1]<=920):
            self.clear()
            return
        self.pending = {j for j in self.pending if not j.done()}
        # Give a pending selection priority over starting a new, potentially
        # expensive template. A missed speculative start is an ordinary click.
        busy = bool(self.pending)
        active = []
        for item in self.entries:
            first = item.frames[0]
            if (item.hover!=hover or len(item.frames)>=4 or
                    not 0<frame.pts-first.pts<=MAX_CLICK or
                    item.frames[-1].index+1!=frame.index):
                item.cancel()
                continue
            if item.job.done() and not item.job.result():
                continue
            if len(self.pending)>=MAX_JOBS:
                item.cancel()
                continue
            item.append(self.workers,frame)
            self.pending.add(item.job)
            active.append(item)
        if not busy and len(self.pending)<MAX_JOBS:
            entry = _Candidate(hover,self.matches)
            entry.append(self.workers,frame)
            self.pending.add(entry.job)
            active.append(entry)
        self.entries = active

    def take(self,history,point,images):
        selected = None
        for item in self.entries:
            if (item.frames[0] is history[0]
                    and len(item.frames)<len(history)
                    and all(a is b for a,b in zip(item.frames,history))):
                selected = item
            else:
                item.cancel()
        self.entries.clear()
        if selected is not None:
            try:
                if selected.job.result(timeout=MAX_WAIT) and selected.point==point:
                    return selected.feed(images)
            except TimeoutError:
                selected.cancel()
        return None
