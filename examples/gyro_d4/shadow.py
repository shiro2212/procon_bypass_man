"""Offline, causal horizontal tracking of a prerecorded screen trajectory.

The unmodified target track includes camera motion. A virtual cursor starts
at the selected center. Its increments have an exact six-frame delay, with
no quantization or controller model. No images, devices or output channels.
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np

from forecast import WINDOW, estimate, linear, damped, turning


STEP, DELAY = 3, 6
# Wait for at least five samples and start on the next three-frame boundary.
FIRST = 6
LIMIT, DEAD = 12., 1.
METHODS = {"予測なし": None, "等速": linear, "フィルタ": estimate}
SCREEN = {
    "加速考慮・初動3F・上限12":(True,LIMIT),
    "加速考慮・初動6F・上限18":(False,18.),
    "加速考慮・初動3F・上限18":(True,18.),
}


@dataclass(frozen=True)
class State:
    x: float                 # Reflected displacement relative to initial center
    pending: float           # Signed displacement still in flight
    change: float | None     # None for no decision, 0 for a deliberate hold
    stopped: bool
    valid: bool              # Is the fixed-frame-delay clock still credible?


def _first_motion(past):
    """Optional single decision at 3F. Four observations must agree."""
    if len(past)!=4 or abs(past[-1][0]-past[0][0]-STEP/60)>.003:
        return None
    steps = [(b[1]-a[1])/(60*(b[0]-a[0])) for a,b in zip(past,list(past)[1:])]
    speed = sum(steps)/3
    if (abs(speed)<.75 or any(s*speed<=0 for s in steps)
            or max(abs(s-speed) for s in steps)>max(1.5,abs(speed)*.6)):
        return None
    x = past[-1][1]+speed*DELAY
    return (x,past[-1][2]) if 0<=x<1920 else None


def _weighted_velocity(past,dt):
    """Project from the latest point using the validated history in trace()."""
    t,x,y = past[-1]

    def slope(n):
        earlier,old_x,_ = past[-1-n]
        return (x-old_x)/(t-earlier)

    # Average nearby baselines around the three-frame decision interval.
    # Exclude the one-frame slope, which magnifies pixel-scale jitter.
    vx = (slope(2)+2*slope(3)+slope(4))/4
    future = x+dt*vx
    return (future,y) if 0<=future<1920 else None


def trace(rows, method, *, early=False, limit=LIMIT):
    """No truth argument. Record virtual state after each current observation."""
    if limit not in (LIMIT,18.):
        raise ValueError("仮想移動上限を確認してください。")
    if method=="加速考慮":
        predict = turning
    elif method=="短期減衰":
        predict = damped
    elif method=="速度加重":
        predict = _weighted_velocity
    elif method=="直近5枚":
        def predict(past,dt):
            return linear(list(past)[-5:],dt)
    else:
        predict = METHODS[method]
    if not rows:
        return {}
    first = rows[0].frame
    past = deque(maxlen=WINDOW)
    pending = {}
    states = {}
    x = 0.
    origin = None
    stopped = False
    valid = True
    for index,r in enumerate(rows):
        if (r.frame != first+index or not isfinite(r.pts) or r.pts<0 or
                (index and not .009 <= r.pts-rows[index-1].pts <= .026) or
                (index>=DELAY and abs(r.pts-rows[index-DELAY].pts-DELAY/60)>.003)
                or r.stop in ("PTS間隔","同一画像","映像形式")):
            # Timing cannot be reconstructed after a gap. Never retroactively
            # apply a stale step or silently restart using a later center.
            valid = False
            pending.clear()
        if valid:
            x += pending.pop(r.frame,0.)
        if not valid or r.stop or r.center is None or len(r.center)!=2 or not all(
                isfinite(z) and 0<=z<lim for z,lim in zip(r.center,(1920,1080))):
            stopped = True
        change = None
        if not stopped:
            if index==0:
                origin = r.center[0]
            past.append((r.pts,*r.center))
            if (index>=FIRST or (early and index==STEP)) and index%STEP==0:
                if index<FIRST:
                    point = _first_motion(past)
                else:
                    point = r.center if predict is None else predict(past,DELAY/60)
                if point is not None:
                    # Entries already scheduled will arrive before this one.
                    error = point[0]-origin-x-sum(pending.values())
                    change = 0. if abs(error)<=DEAD else max(-limit,min(limit,error))
                    pending[r.frame+DELAY] = change
        states[r.frame] = State(x,sum(pending.values()),change,stopped,valid)
    return states


def _merge(intervals):
    """Union of closed intervals, including fractional positions."""
    result = []
    for a,b in sorted(intervals):
        if a>b:
            continue
        if result and a<=result[-1][1]:
            result[-1] = result[-1][0],max(b,result[-1][1])
        else:
            result.append((a,b))
    return result


def reachability(first,known):
    """After scoring only. Bound horizontal hits from the movement cap alone.

    Relax stops, timing faults and the dead zone. An ideal trajectory may
    know all destinations in advance. No trajectory or actions are returned.
    """
    # positions[j] holds all distances from the origin that can be reached
    # with at least j hits so far. Preserve disjoint choices after a turn.
    positions = [[(0.,0.)]]
    previous = first+FIRST+DELAY-STEP
    outside = 0
    for frame,target in known:
        if frame<=previous or (frame-previous)%STEP or not isfinite(target):
            raise ValueError("横追従の採点位置と順序を確認してください。")
        budget = LIMIT*((frame-previous)//STEP)
        previous = frame
        expanded = [_merge((a-budget,b+budget) for a,b in group)
                    for group in positions]
        if abs(target)>expanded[0][0][1]+5:
            outside += 1
        positions = [expanded[0]]
        for j,group in enumerate(expanded):
            keep = expanded[j+1] if j+1<len(expanded) else []
            hit = [(max(a,target-5),min(b,target+5)) for a,b in group]
            possibilities = _merge(keep+hit)
            if possibilities:
                positions.append(possibilities)
    return outside,len(positions)-1


def summary(rows,truth):
    """Score relative displacement at labeled destinations, including holds.

    A skipped prediction keeps the virtual cursor where committed motion
    places it. After loss it may coast for up to six frames. Missing or
    invalid clocks stay in the hit denominator but have no numeric error.
    """
    if not rows or truth.get(rows[0].frame) is None:
        return ["横追従の模擬比較は初期の目視位置がなく採点不可"]
    first = rows[0].frame
    x0 = truth[first][0]
    grid = range(first+FIRST+DELAY,rows[-1].frame+1,STEP)
    known = [(k,truth[k][0]-x0) for k in grid if truth.get(k) is not None]
    lines = ["横追従の模擬比較　画面上の初期位置からの変化。カメラ移動を含む。実機出力なし。",
             f"初回{FIRST}F後、以後{STEP}Fごと、反映{DELAY}F後（60fps換算100ms）。"
             f"1回最大{LIMIT:g}px、差{DEAD:g}px以内は静止。未反映分を差し引く。",
             f"目視{len(known)}/{len(grid)}点。見送り・停止後も残った位置で採点。"
             "時刻不良は分母に残し誤差集計から除外。"]
    if not known:
        return lines
    outside,ceiling = reachability(first,known)
    lines.append(f"初動{FIRST}F・上限{LIMIT:g}pxで届かない点 {outside}/{len(known)}　"
                 f"全正解を事前に知り停止も無視した理論上限 {ceiling}/{len(known)}点")
    for name in (*SCREEN,"加速考慮","短期減衰",*METHODS):
        early,limit = SCREEN.get(name,(False,LIMIT))
        states = trace(rows,"加速考慮" if name in SCREEN else name,early=early,limit=limit)
        errors = []
        skips = stops = 0
        for k,goal in known:
            current,source = states.get(k),states.get(k-DELAY)
            if source is None or source.stopped:
                stops += 1
            elif source.change is None:
                skips += 1
            if current and current.valid:
                errors.append(abs(goal-current.x))
        spread = ""
        if errors:
            mid,p95 = np.percentile(errors,[50,95])
            spread = f" 中央値{mid:.2f} p95 {p95:.2f}px"
        lines.append(f"  {name} 5px以内{sum(e<=5 for e in errors)}/{len(known)}"
                     f" 見送り{skips} 停止済み{stops} 時刻不良{len(known)-len(errors)}"+spread)
    return lines


def local_segments(rows):
    """Independent virtual trials. Never carry state across missing camera data.

    Begin on the next three-frame boundary after a background interruption.
    An appearance loss ends ALL trials. X is now measured in a local reference
    frame. Save the observed background offset for restoring screen coordinates
    only when scoring. This is not an automatic re-arm for a real device.
    """
    from dataclasses import replace
    chunk = []
    offsets = {}
    camera_x = 0.
    for r in rows:
        if r.stop or not r.center:
            break
        if chunk and r.flow is None:
            yield chunk,offsets
            chunk,offsets = [],{}
        if not chunk:
            if (r.frame-rows[0].frame)%STEP:
                continue
            origin = r.center[0]
            camera_x = 0.
        else:
            camera_x += r.flow[0]
        # Place the measured horizontal displacement around a virtual origin.
        x = 960+r.center[0]-origin-camera_x
        if not 0<=x<1920:
            break
        chunk.append(replace(r,center=(x,540.)))
        offsets[r.frame] = origin+camera_x
    if chunk:
        yield chunk,offsets


# Keep all methods on the same score grid, including those which can
# act earlier. The larger budget is a separate sensitivity check.
LOCAL = {
    "初動3F・上限12":("直近5枚",True,LIMIT),
    "初動3F・上限18":("直近5枚",True,18.),
    "直近5枚・初動6F・上限18":("直近5枚",False,18.),
    "速度加重・初動6F・上限12":("速度加重",False,LIMIT),
    "速度加重・初動3F・上限12":("速度加重",True,LIMIT),
    "速度加重・初動6F・上限18":("速度加重",False,18.),
    "速度加重・初動3F・上限18":("速度加重",True,18.),
}


def local_errors(rows,truth):
    """Score only uninterrupted intervals. Label data cannot affect trace()."""
    errors = {name:[] for name in (*METHODS,"直近5枚",*LOCAL)}
    lengths = []
    for chunk,offsets in local_segments(rows):
        if len(chunk)<=FIRST+DELAY:
            continue
        lengths.append(len(chunk))
        for name in errors:
            method,early,limit = LOCAL.get(name,(name,False,LIMIT))
            states = trace(chunk,method,early=early,limit=limit)
            for r in chunk[FIRST+DELAY::STEP]:
                k = r.frame
                if states[k].valid and truth.get(k) is not None:
                    errors[name].append(abs(states[k].x+offsets[k]-truth[k][0]))
    return lengths,errors


def local_summary(rows,truth):
    lengths,errors = local_errors(rows,truth)
    grid = rows[FIRST+DELAY::STEP]
    total = sum(truth.get(r.frame) is not None for r in grid)
    lines = [f"背景を差し引いた横追従　有効な連続区間{len(lengths)}本。"
             "各区間で初期化し、見送りも採点。連続した実機操作ではありません。",
             "初動と上限の省略時は6F・12px。手法名の省略時は直近5枚。"]
    for name,err in errors.items():
        text = f"  {name} 評価{len(err)}/{total}点"
        if err:
            mid,p95 = np.percentile(err,[50,95])
            text += f" 5px以内{sum(e<=5 for e in err)}件 中央値{mid:.2f} p95 {p95:.2f}px"
        lines.append(text)
    return lines
