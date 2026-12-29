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
from outline import proposal_center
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


def _moving(window, first, candidate, boxes):
    """Check motion using the original D4 template, never a new selection."""
    if len(window)<Selector.WINDOW:
        return ()
    box = align(window[0][1],candidate)
    if dist((candidate.x,candidate.y),(box.x,box.y))>.15*candidate.h:
        return ()
    center = proposal_center(window[0][1],candidate,box)
    if center is None or dist((candidate.x,candidate.y),center)>.15*candidate.h:
        return ()
    rows = _track(window,first,replace(box,x=center[0],y=center[1]))
    if not rows or rows[4].center is None or rows[4].pts-rows[0].pts<.060:
        return ()
    # Require a unique repeat detection near the moving center. Missing
    # detections are not replacements, and a rival inside the body vetoes it.
    confirmed = False
    for row,detections in zip(rows[:5],boxes[:5]):
        nearby = []
        for d in detections:
            dx,dy = abs(d.x-row.center[0]),abs(d.y-row.center[1])
            if ((dx<=.35*row.height and dy<=.5*row.height)
                    or (dx<=d.w/2 and dy<=d.h/2)):
                nearby.append(d)
        if len(nearby)>1:
            return ()
        if nearby:
            d = nearby[0]
            if not .75<=d.h/row.height<=4/3 or dist((d.x,d.y),row.center)>max(8,.15*row.height):
                return ()
            if row.frame>first:
                confirmed = True
    return rows[4:] if confirmed else ()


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
