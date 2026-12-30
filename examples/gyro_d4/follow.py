"""Replay one manually selected balloon. No capture device or control interface."""
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from math import dist, hypot, isfinite
from time import perf_counter

import cv2 as cv
import numpy as np

from camera import displacement, prepare, parallel_motion
from forecast import estimate, linear, WINDOW, damped, turning

from appearance import Target, outlines, click_work
from shelf import Shelf
from outline import confirm, initial_height
from pan import near_step, pan_step, shelf_step


@dataclass(frozen=True)
class Seed:
    x: float
    y: float
    h: float | None = None


@dataclass(frozen=True)
class Row:
    frame: int
    pts: float
    center: tuple | None
    flow: tuple | None = None
    relative: tuple | None = None  # Per-interval px/s after subtracting local background
    velocity: tuple | None = None  # Robust recent relative velocity
    stop: str = ""
    cost_ms: float | None = None
    shelf: bool = False
    height: float | None = None


def relative_speed(recent):
    """Estimate only from recent measured pairs. Do not bridge a lost target."""
    valid = [v for v in recent if v is not None]
    if len(valid)<5 or recent[-1] is None:
        return None
    mid = tuple(map(float,np.median(valid,axis=0)))
    if (dist(mid,valid[-1])>130 or
            np.median([dist(mid,v) for v in valid])>85 or
            any(hypot(*v)>75 and np.dot(v,mid)<0 for v in valid[-2:])):
        return None
    return mid


def consistent_step(pos, hit, anchor, height, steps):
    """For a large, already moving outline, allow small changes in stride."""
    if dist(anchor,hit)<=12:
        return True
    if height<120 or len(steps)<3 or dist(anchor,hit)>min(16.,.1*height):
        return False
    step = hit[0]-pos[0],hit[1]-pos[1]
    prior = tuple(map(float,np.median(steps,axis=0)))
    return (dist(step,prior)<=5 and all(np.dot(step,d)>0 for d in steps)
            and dist((hit[0]-anchor[0],hit[1]-anchor[1]),prior)<=6)


def observe(images, first, seed, *, match_pool=None, target_image=None, verify_clipped=None,
            verify_slim=None):
    """Yield the selected trajectory. A stop is terminal, including on a new match."""
    pts,prev = next(images)
    if (not isfinite(pts) or pts<0 or not isfinite(seed.x) or not isfinite(seed.y)
            or (seed.h is not None and not isfinite(seed.h))):
        raise ValueError("開始時刻または初期位置を確認してください。")
    # Color conversion is local to the selected target. Background motion,
    # shelf references and duplicate checks must always see the raw pixels.
    reference = prev if target_image is None else target_image(prev,(seed.x,seed.y))
    split = False
    if seed.h is None:
        height,split = initial_height(reference,(seed.x,seed.y),verify_slim=verify_slim)
        seed = Seed(seed.x,seed.y,height)
    # Only jobs that read immutable pixels use the match pool. These jobs
    # never wait for another job on that pool, even with one worker.
    pending = shelf = None
    if match_pool is not None:
        pending = match_pool.submit(prepare,prev,seed.x,seed.y,seed.h,
                                    precompute=parallel_motion.get())
        work = click_work.get()
        shelf = match_pool.submit(work.shelf if work is not None else Shelf,prev,seed)
        del work
    ref = Target(reference,seed,measured_split=split,match_pool=match_pool,
                 verify_clipped=verify_clipped,verify_slim=verify_slim)
    del reference
    wall = shelf.result() if shelf else Shelf(prev,seed)
    shelf_reference = ref.initial<120 and bool(wall.posts)
    pos = seed.x,seed.y
    yield Row(first,pts,pos,height=seed.h)
    stop = ""
    steps = deque(maxlen=3)
    recent = deque(maxlen=WINDOW-1)
    for i,(stamp,image) in enumerate(images,first+1):
        if stop:
            yield Row(i,stamp,None,stop=stop)
            continue
        start = perf_counter()
        dt = stamp-pts
        flow = speed = velocity = hit = support = None
        if not .009<=dt<=.026:
            stop = "PTS間隔"
        elif image.shape!=(1080,1920,3) or image.dtype!=np.uint8:
            stop = "映像形式"
        elif np.array_equal(prev[::64,::64],image[::64,::64]) and np.array_equal(prev,image):
            stop = "同一画像"
        else:
            candidate = None
            if pending is None:
                flow = displacement(prev,image,*pos,ref.height)
                support = wall.step(image,pos)
            else:
                if target_image is None and not ref.check_pose and ref.side is None:
                    candidate = match_pool.submit(ref.anticipate,image,pos,ref.height)
                # Independent shelf templates can run during optical flow.
                posts = match_pool.submit(wall.step,image,pos) if wall.posts else None
                flow = displacement(prev,image,*pos,ref.height,prepared=pending.result())
                support = posts.result() if posts else wall.step(image,pos)
            # With no general background estimate, search around the
            # previous center. Relative speed still needs a valid reference.
            anchor = pos if flow is None else (pos[0]+flow[0],pos[1]+flow[1])
            pan = None
            blocked = False
            if wall.disagreement and flow is None and shelf_reference:
                # Disagreeing posts cannot report background or velocity. A
                # coherent large turn can still be independently confirmed.
                torso = near_step(prev,image,pos,ref.height,steps)
                if (torso is not None and dist(torso,support)<=6 and
                        all(dist(torso,p.last)<=11 for p in wall.posts)):
                    pan = torso
                elif any(hypot(*p.last)>32 for p in wall.posts):
                    # Another object may still occupy the old search area.
                    blocked = True
            if wall.disagreement or (
                    support is not None and flow is not None and dist(support,flow)>6):
                support = None
            # When ordinary flow is missing, a large, independently
            # measured pan may move the target beyond the old search box.
            # Never select a new object by shifting a search away from a rival.
            if ref.initial<120 and support is not None and len(steps)>=3:
                if hypot(*support)>=18:
                    pan = support
            elif ref.initial>=120 and flow is None and support is None:
                pan = near_step(prev,image,pos,ref.height,steps)
            search = anchor
            if pan is not None and flow is None:
                search = pos[0]+pan[0],pos[1]+pan[1]
            before = ref.height
            target = image if target_image is None else target_image(image,search)
            if not blocked:
                hit = (ref.locate(target,search,candidate.result()) if candidate is not None
                       else ref.locate(target,search))
            if not blocked and hit is None and not ref.scale_stop and len(steps)>=3:
                check = support
                if check is None and shelf_reference and not wall.posts:
                    check = shelf_step(prev,image,pos,before,steps)
                if check is not None:
                    expected = (pos[0]+check[0],pos[1]+check[1])
                    hit = confirm(target,expected,ref,search)
                    if hit is not None and support is None and dist(hit,expected)>6:
                        hit = None
                if hit is not None:
                    ref.scale_stop = ref.scale.accept(target,hit,ref.height,ref.ref,ref.unit)
                    if ref.scale_stop:
                        hit = None
            if hit is not None and search!=anchor:
                prior = list(outlines(target,anchor,before))
                if (dist(hit,search)>(11 if support is not None else 5) or len(prior)>1 or
                        any(dist(c,hit)>10 for c,_ in prior)):
                    hit = None
            if hit is None:
                stop = ref.scale_stop or "外観または候補不明"
            elif ((dist(pos,hit)>32 and not pan_step(pos,hit,pan,steps))
                    or (flow is not None and not
                        consistent_step(pos,hit,anchor,ref.height,steps))):
                stop = "位置の飛び"
            else:
                if support is not None:
                    flow = support
                flow = wall.background(image,flow)
                if flow is not None:
                    speed = ((hit[0]-pos[0]-flow[0])/dt,(hit[1]-pos[1]-flow[1])/dt)
        if stop:
            hit = None
            recent.clear()
        else:
            # Start with the accepted position only. No future image, click,
            # motion decision or permission participates in this work.
            if match_pool is not None:
                pending = match_pool.submit(prepare,image,*hit,ref.height,
                                            precompute=parallel_motion.get())
            steps.append((hit[0]-pos[0],hit[1]-pos[1]))
            recent.append(speed)
            # Only the opt-in D5 preview derives its own screen velocity
            # directly from measured centers; it never reads Row.velocity.
            if not parallel_motion.get():
                velocity = relative_speed(recent)
        yield Row(i,stamp,hit,flow,speed,velocity,stop,(perf_counter()-start)*1000,
                  support is not None,ref.height if hit is not None else None)
        prev,pos,pts = image,hit,stamp


def forecasts(rows, horizon, *, include_paired=False):
    """Only earlier/current screen positions and PTS enter any prediction."""
    past = deque(maxlen=WINDOW)
    for r in rows:
        if r.center is None or r.stop:
            past.clear()
            return
        past.append((r.pts,*r.center))
        if len(past)>=5:
            points = (r.center,linear(past,horizon),estimate(past,horizon),
                      damped(past,horizon),turning(past,horizon))
            if include_paired:
                points += (turning(past,horizon,paired_x=True),)
            yield r.frame,points


def recording(video, seek, first, last, t0, t1):
    """Read a bounded local recording. Both endpoints must match the manifest."""
    if (not video.is_file() or video.suffix.lower() not in (".mp4",".mov",".mkv",".m4v",".avi")
            or not 0<=seek<=first<last<=seek+900 or not 0<=t0<t1):
        raise ValueError("ローカル録画と短い区間を指定してください。")
    cap = cv.VideoCapture(str(video.resolve()))
    try:
        if (not cap.isOpened() or not cap.set(cv.CAP_PROP_POS_FRAMES,seek)
                or not abs(cap.get(cv.CAP_PROP_POS_FRAMES)-seek)<=.5):
            raise ValueError("シーク位置を確認できません。")
        for _ in range(first-seek):
            if not cap.grab():
                raise ValueError("開始前に録画が途切れました。")

        for k in range(first,last+1):
            ok,image = cap.read()
            if not ok or image.shape!=(1080,1920,3):
                raise ValueError("録画末尾または解像度変更です。")
            pts = cap.get(cv.CAP_PROP_POS_MSEC)
            if not isfinite(pts) or pts<0:
                raise ValueError("映像の時刻を読み取れません。")
            if (k==first and abs(pts-t0)>1) or (k==last and abs(pts-t1)>1):
                raise ValueError("参照時刻が一致しません。採点を中止します。")
            yield pts/1000,image
    finally:
        cap.release()


def replay(video, seek, first, last, seed, t0, t1):
    with closing(recording(video,seek,first,last,t0,t1)) as images:
        return list(observe(images,first,seed))
