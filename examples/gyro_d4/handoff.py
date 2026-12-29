"""Offline comparison of D3 stationary selection and a moving D4 proposal.

Both experiments run once per 13-image window. No labels enter either
selector. A D4 proposal is provisional until five consecutive observations
and a new, independent detection agree. Never publish earlier positions.
"""
from dataclasses import dataclass, replace
from math import dist

from follow import Seed, observe
from geometry import align
from observe import Observer
from near_pose import extent
from outline import proposal_center, small_axis
from scale_track import band_span
from selection import Detection, Selector


@dataclass(frozen=True)
class Trial:
    boxes: tuple
    candidate: Detection | None
    locked: bool
    stationary: tuple
    moving: tuple


def _track(window, first, box):
    rows = observe(iter(window),first,Seed(box.x,box.y))
    try:
        start = next(rows)
    except ValueError:
        return ()
    return (start,*rows)


def _near(row,d):
    dx,dy = abs(d.x-row.center[0]),abs(d.y-row.center[1])
    return ((dx<=.35*row.height and dy<=.5*row.height)
            or (dx<=d.w/2 and dy<=d.h/2))


def _matches(row,d):
    return (.75<=d.h/row.height<=4/3
            and dist((d.x,d.y),row.center)<=max(8,.15*row.height))


def _off_axis(image,row,d):
    """A shifted stripe may explain a missed repeat. Never count it as a hit."""
    h = row.height
    if (h>=120 or not 60<=d.h<=330 or not .90*h<=d.h<=1.10*h
            or dist((d.x,d.y),row.center)>.20*h):
        return False
    box = align(image,d)
    position = box.x,box.y
    if dist(position,row.center)>4:
        return False
    axis = small_axis(image,position,h)
    return axis is not None and dist(axis,row.center)<=4


def _striped(image,center,height):
    span = band_span(image,center,height,core=True)
    return span is not None and .30*height<=span<=.36*height


def _crossing(window,rows,boxes,nearby):
    """Identify one smaller neighbor entering the edge of a large target.

    Require three separate prior detections of both, one overlap, then a
    clear repeat of the original target, all within the confirmation window.
    Never move the D4 track or initialize from the smaller detection.
    """
    if any(len(nearby[i])!=1 or not _matches(rows[i],nearby[i][0])
           for i in (0,1,2,4)):
        return False
    target = rows[3]
    other = [d for d in nearby[3] if not _matches(target,d)]
    if len(other)!=1 or len(nearby[3])>2:
        return False
    rival = other[0]
    if target.height<120 or rival.h>=.75*target.height:
        return False
    # Trace backwards only through unambiguous measurements of the small
    # body. Require a continuous approach from the same side, at a distinct
    # scale. Disallow abrupt changes in direction or a crossing of the core.
    side = 1 if rival.x>target.center[0] else -1
    gap = side*(rival.x-target.center[0])
    if gap<.22*target.height:
        return False
    last,step = rival,None
    for i in (2,1,0):
        row = rows[i]
        candidates = [d for d in boxes[i] if d!=nearby[i][0]
                      and dist((d.x,d.y),(last.x,last.y))<=.25*rival.h]
        if len(candidates)!=1:
            return False
        d = candidates[0]
        separation = side*(d.x-row.center[0])
        motion = last.x-d.x,last.y-d.y
        if (not .94*rival.h<=d.h<=1.06*rival.h or d.h>=.8*row.height
                or separation<=gap or (step is not None and dist(motion,step)>.05*rival.h)):
            return False
        if not _striped(window[i][1],(d.x,d.y),d.h):
            return False
        last,step,gap = d,motion,separation
    # The originally selected larger body must keep its own four native
    # stripes throughout, even when D3 can only see the smaller one.
    for (_,image),row in zip(window,rows):
        if (abs(row.height-target.height)>.06*target.height
                or not _striped(image,row.center,row.height)):
            return False
    if len(nearby[3])==1:
        # No large D3 box on the overlap frame. Measure crown and feet.
        ends = extent(window[3][1],target.center,target.height)
        if ends is None or abs(ends[1]-target.height)>.04*target.height:
            return False
    elif not _striped(window[3][1],(rival.x,rival.y),rival.h):
        return False
    repeat = align(window[4][1],nearby[4][0])
    return dist((repeat.x,repeat.y),rows[4].center)<=.05*rows[4].height


def _confirmed(window,rows,boxes):
    if len(boxes)!=Selector.WINDOW:
        return False
    nearby = [[d for d in detections if _near(row,d)]
              for row,detections in zip(rows,boxes)]
    confirmed = False
    for i,group in enumerate(nearby):
        if not group:
            continue
        if len(group)==1 and _matches(rows[i],group[0]):
            if i:
                confirmed = True
        elif i and len(group)==1 and _off_axis(window[i][1],rows[i],group[0]):
            continue
        elif i==3:
            return _crossing(window,rows,boxes,nearby)
        else:
            return False
    return confirmed


def _moving(window, first, candidate, boxes):
    """Check motion using the original D4 template, never a new selection."""
    if len(window)<Selector.WINDOW:
        return ()
    box = align(window[0][1],candidate)
    if dist((candidate.x,candidate.y),(box.x,box.y))>.15*candidate.h:
        return ()
    neighbor = any(d.h<.8*candidate.h and abs(d.x-candidate.x)<=candidate.w
                   and abs(d.y-candidate.y)<=d.h/2 for d in boxes[0])
    center = proposal_center(window[0][1],candidate,box,neighbor=neighbor)
    if center is None or dist((candidate.x,candidate.y),center)>.15*candidate.h:
        return ()
    rows = _track(window,first,replace(box,x=center[0],y=center[1]))
    if not rows or rows[4].center is None or rows[4].pts-rows[0].pts<.060:
        return ()
    return rows[4:] if _confirmed(window[:5],rows[:5],boxes[:5]) else ()


def trial(window,first):
    """Compare independent branches on the same frames without changing D3."""
    if len(window)!=13:
        raise ValueError("選択の比較には13枚必要です。")
    observer = Observer(1920,1080,60)
    candidate = None
    boxes = []
    stationary = ()
    lock = None
    for i,(pts,image) in enumerate(window):
        detected,state,_ = observer.step(image,pts)
        boxes.append(detected)
        if i==0 and state.state=="confirm":
            # The unmodified selector already rejected ties and duplicate
            # detections. Reproduce its first choice, never a runner-up.
            candidate = min((d for d in detected if d.score>=observer.selector.min_score),
                            key=lambda d:dist((960,540),(d.x,d.y)))
        # Motion can invalidate a stationary anchor without corrupting
        # the images. A frozen stream or bad clock ends both experiments.
        if state.reason in ("repeated_frames","time","invalid"):
            window = window[:i]
            break
        if lock is None and state.state=="locked":
            lock = i,state.target
    if lock is not None:
        i,box = lock
        stationary = _track(window[i:],first+i,box)
    moving = _moving(window,first,candidate,boxes) if candidate is not None else ()
    return Trial(tuple(boxes[0]),candidate,lock is not None,stationary,moving)


@dataclass
class Scores:
    trials: int = 0
    locked: int = 0
    stationary: int = 0
    stationary_done: int = 0
    candidates: int = 0
    confirmed: int = 0
    complete: int = 0
    visible: int = 0
    found: int = 0
    chosen: int = 0
    chosen_confirmed: int = 0
    chosen_complete: int = 0
    known: int = 0
    close: int = 0

    def record(self,result,first,truth):
        self.trials += 1
        self.locked += int(result.locked)
        def completed(rows):
            return (len(rows)>1 and rows[-1].frame==first+12
                    and rows[-1].center is not None)
        if result.stationary:
            self.stationary += 1
            self.stationary_done += int(completed(result.stationary))
        self.candidates += int(result.candidate is not None)
        if result.moving:
            self.confirmed += 1
            self.complete += int(completed(result.moving))
        # A sparse label identifies one earlier manual choice, not every
        # valid balloon. Never count an unlabelled selection as a false hit.
        start = truth[first]
        if start is None:
            return
        self.visible += 1
        def corresponds(d):
            return dist(start,(d.x,d.y))<=max(8,.15*d.h)
        matches = [box for box in result.boxes if corresponds(box)]
        self.found += int(bool(matches))
        if len(matches)!=1 or result.candidate!=matches[0]:
            return
        self.chosen += 1
        self.chosen_confirmed += int(bool(result.moving))
        self.chosen_complete += int(completed(result.moving))
        centers = {row.frame:row.center for row in result.moving}
        for k in (first+6,first+9,first+12):
            if truth[k] is not None:
                self.known += 1
                if centers.get(k) is not None and dist(centers[k],truth[k])<=5:
                    self.close += 1

    def __str__(self):
        return (f"12Fごとの独立試行 {self.trials}回　D3静止確定 {self.locked}回"
                f"　D4開始 {self.stationary}回　開始後に末尾まで追跡 {self.stationary_done}回\n"
                f"移動確認の試験　冒頭の中央最寄り候補 {self.candidates}回"
                f"　5枚確認 {self.confirmed}回　12F完走 {self.complete}回\n"
                f"冒頭の目視中心あり {self.visible}回　付近に候補あり {self.found}回"
                f"　最寄り候補が一意に対応 {self.chosen}回　うち5枚確認 {self.chosen_confirmed}回"
                f"　完走 {self.chosen_complete}回\n"
                f"一意に対応した試行の6・9・12F後、5px以内 {self.close}/{self.known}点"
                "（確認失敗・停止も分母に含む）")


def sweep(images,first,truth):
    scores = Scores()
    window = []
    for k,sample in enumerate(images,first):
        window.append(sample)
        if len(window)==13:
            result = trial(window,k-12)
            scores.record(result,k-12,truth)
            window = [sample]
    return scores
