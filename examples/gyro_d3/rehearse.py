"""D3 -> D2 virtual bench. Never open a device or send a command.

A stored movie can seed a target. Once it is selected, use only a translated
copy of that frame in memory. Its subsequent motion is entirely hypothetical.
The chart has known ground truth, unlike targets selected in a movie.
"""
import argparse
from dataclasses import dataclass
import json
from math import hypot, isfinite
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from balloon import detect
from observe import Observer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"gyro_d1"), str(ROOT/"gyro_d2")]
from adaptive import AdaptiveTracker
from point_control import Sample, Shot, RADIUS
from point_model import plan, predict, PROFILES


class Stop(ValueError):
    """An inconclusive trial is never an arrival."""


@dataclass(frozen=True)
class Response:
    # Unweighted scenarios, not fitted probabilities or a latency measurement.
    gain: float = .0375
    step_change: int = 0
    trim_px: float = 2.5
    lag_frames: int = 6
    pitch_factor: float = 1.

    def __post_init__(self):
        if (not .02 <= self.gain <= .055 or type(self.step_change) is not int
                or self.step_change not in (-1,0,1) or not 0 <= self.trim_px <= 4
                or type(self.lag_frames) is not int or not 3 <= self.lag_frames <= 12
                or not .7 <= self.pitch_factor <= 1.3):
            raise ValueError("仮定値がシミュレーションの範囲外です。")

    def motion(self,command,i,trim,trim_at):
        nx,gz,ny,gy = command
        # Each observable step is on the video clock, not the USB clock.
        count = {0:0,3:2,6:5,12:10}[nx] + (self.step_change if nx >= 6 else 0)
        steps = max(0,i-self.lag_frames+1)
        dx = -gz*self.gain*min(count,steps)
        if trim_at is not None and i >= trim_at+1+self.lag_frames:
            dx -= trim/60*self.trim_px
        fraction = min(1.,steps/(5 if ny == 6 else 2))
        # Approximate static vertical response while the trigger is held.
        pitch_gain = (.240 if gy < 0 else .209) * (1 if ny==6 else .5)
        return dx,gy*pitch_gain*self.pitch_factor*fraction


def chart(dx,dy):
    """Non-game calibration card. The known center is (960+dx,540+dy)."""
    if abs(dx)>450 or abs(dy)>240:
        raise ValueError("校正図の指定範囲を超えました。")
    bg = np.random.default_rng(12).integers(50,164,(180,320),np.uint8)
    a = cv.cvtColor(cv.resize(bg,(1920,1080)),cv.COLOR_GRAY2BGR)
    x,y = 960+dx,540+dy
    a[y-51:y+51,x-30:x+30] = (30,145,160)
    for row in (y-22,y-10,y+2,y+14):
        a[row-3:row+3,x-12:x+12] = (25,25,25)
    return a


def acquire(stream,fps):
    """Use actual D3 decisions. Invalid clips cannot fall back to a chart."""
    observer = Observer(1920,1080,fps,refine=True)
    for n,(pts,a) in enumerate(stream,1):
        _,sel,_ = observer.step(a,pts)
        if sel.state == "blocked":
            raise Stop("選択停止 "+sel.reason)
        if sel.state == "locked":
            return a,sel.target,n
    raise Stop("連続確認できた対象がありません。")


def card_seed(x,y):
    a = chart(x,y)

    def frames():
        for i in range(6):
            # A changing counter well outside the test regions.
            a[0,0] = i
            yield i/60,a

    return acquire(frames(),60.)


def movie_seed(path,start,count):
    path = Path(path).expanduser().resolve()
    if (not path.is_file() or path.suffix.lower() not in (".mp4",".mov",".mkv",".avi",".m4v")
            or start < 0 or not 5 <= count <= 3600):
        raise ValueError("ローカル動画、開始位置、探索枚数を確認してください。")
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise Stop("動画を開けません。")
        fps = cap.get(cv.CAP_PROP_FPS)
        if not 10 <= fps <= 240:
            raise Stop("映像のfpsが範囲外です。")
        if start and (not cap.set(cv.CAP_PROP_POS_FRAMES,start)
                      or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-start) > .5):
            raise Stop("指定位置の確認に失敗しました。")

        def frames():
            for _ in range(count):
                ok,frame = cap.read()
                if not ok:
                    break
                yield cap.get(cv.CAP_PROP_POS_MSEC)/1000,frame

        return acquire(frames(),fps)
    finally:
        cap.release()


def choose(x,y,*,staged,long_first=False):
    """Plan one stage. Pitch must be zero until the final hold."""
    if not all(isfinite(v) for v in (x,y)):
        raise Stop("座標が不正です。")
    if hypot(x,y) <= RADIUS:
        return None
    dx,dy = round(x),round(y)
    # Only the offline planner can leave a small perpendicular component
    # untouched. Preserve one pixel of margin for measurement uncertainty.
    if abs(dx) <= 4:
        dx = 0
    if abs(dy) <= 4:
        dy = 0
    if not dx and not dy:
        raise Stop("対角の残差が許容範囲を超えます。")
    try:
        if dy:
            plan(0,dy)
        if abs(dx)>60:
            if not staged or abs(dx)>110:
                raise Stop("水平範囲外です。")
            # Leave a margin up to the original 60px bound for stage two.
            if long_first and abs(dx) >= 90:
                # Limit the second exposure to gain uncertainty. Keep
                # the same 60px maximum, only on sufficiently long spans.
                return (60 if dx>0 else -60),0
            return round(dx/2),0
        plan(dx,dy)
    except ValueError as exc:
        raise Stop(str(exc)) from exc
    return dx,dy


def translate(a,x,y):
    return cv.warpAffine(a,np.float32([[1,0,-x],[0,1,-y]]),(1920,1080),
                         flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)


def associate(anchor,dx,dy,boxes):
    """Reproject the original box. Never choose the new closest to center."""
    x,y = anchor.x-dx,anchor.y-dy
    near = [b for b in boxes if b.score>=.70 and
            abs(b.x-x) <= max(anchor.w,b.w)/2 and abs(b.y-y)<=max(anchor.h,b.h)/2]
    if len(near)!=1:
        raise Stop("移動後の候補が消失または競合しました。")
    b = near[0]
    if (not .8 <= b.h/anchor.h <= 1.25 or not .8 <= b.w/anchor.w <= 1.25
            or hypot(b.x-x,b.y-y)>5):
        raise Stop("背景移動と検出位置が一致しません。")
    return b


def rescale(command, prior):
    """Experimental on this virtual bench only. No transfer across durations.

    Use a half correction in the same direction, at most ten percent.
    Reject transfers to a different report count or incompatible response.
    """
    nx,gz,ny,gy = command
    if prior is None or not nx or nx != prior["reports"][0]:
        return command
    nominal = -prior["raw_gz"]*nx/32
    measured = prior["plateau_x"]
    if not nominal or nominal*gz >= 0 or measured is None:
        return command
    ratio = measured/nominal
    if not .70 <= ratio <= 1.30:
        return command
    adjust = min(1.10,max(.90,.5+.5/ratio))
    proposed = nx,round(gz*adjust),ny,gy
    try:
        predict(*proposed)
    except ValueError:
        return command
    return proposed


def stage(image,anchor,target,profile,response,prior=None):
    # The timing below belongs to a virtual 60 Hz stream, not CPU time.
    shot = Shot(target,profile=profile)
    original = shot.command
    shot.command = rescale(original,prior)
    nx,gz,ny,_ = shot.command
    plateau = None
    first,stop,release = 1.,1.+max(nx,ny)/75,2.2
    tracker = AdaptiveTracker(cv.cvtColor(image,cv.COLOR_BGR2GRAY))
    if not tracker.usable:
        raise Stop("背景の基準を決められません。")
    trim,trim_at = 0,None
    peak = 0.
    previous = None
    for i in range(-36,74):
        clock = first+i/60
        physical = response.motion(shot.command,i,trim,trim_at)
        if physical != previous:
            # Deterministic held views are identical. Process every *new*
            # view once. Do not use this simulation cache for real video.
            view = translate(image,*physical)
            bx,by,quality = tracker.measure(cv.cvtColor(view,cv.COLOR_BGR2GRAY))
            dx,dy = -float(bx),-float(by)
            error = hypot(dx-physical[0],dy-physical[1])
            peak = max(peak,error)
            current = associate(anchor,dx,dy,detect(view,refine=True))
            previous = physical
        written = trim_at is not None and i>trim_at
        state = ("idle" if i<0 else "active" if clock<stop else
                 "hold" if clock<release else "release")
        count = max(0,1+i*75//60)
        status = dict(state=state,id=int(i>=0),age=0.,first=first if i>=0 else None,
                      stop=stop if clock>=stop else None,release=release if state=="release" else None,
                      x=min(count,nx),y=min(count,ny),trim=trim if written else 0,
                      trim_time=first+(trim_at+1)/60 if written else None,startup=0)
        sample = Sample(clock-.008,clock,dx,dy,float(quality),float(tracker.check_px or 0.))
        _,pulse = shot.update(sample,status,clock+.002)
        # Use the observed plateau *before* any trim could move the view.
        if plateau is None and clock >= stop+.20:
            recent = [s.x for s in shot.frames[-6:]]
            if max(recent)-min(recent) <= 1:
                plateau = float(np.median(recent))
        if pulse:
            if trim_at is not None or abs(pulse)!=60:
                raise Stop("微調整の上限を超えました。")
            trim,trim_at = pulse,i
        if shot.done:
            score = shot.score(status)
            return view,current,physical,dict(target=target,reports=[nx,ny],trim=bool(trim),
                raw_gz=gz,plateau_x=plateau,rescaled=shot.command!=original,
                simulated_arrival_ms=score["arrival_ms"],position=[dx,dy],
                tracking_max_error_px=peak,hold_error_px=score["error"],
                seen_offset=[current.x-960,current.y-540])
    raise Stop("模擬試行が終了しませんでした。")


def run(seed,profile="standard",response=Response(),*,staged=False,truth=None,adapt=False,second=None,long_first=False):
    """One isolated simulation with at most one yaw-only intermediate stage."""
    if (adapt or long_first) and not staged:
        raise ValueError("段階移動のオプションには --staged が必要です。")
    image,anchor,frames = seed
    x,y = anchor.x-960,anchor.y-540
    out = dict(synthetic_motion=True,profile=profile,assumptions=vars(response),
               lock_frame=frames,initial=[x,y],stages=[],status="stopped",
               detection_error_px=None,truth_error_px=None,final_px=None)
    if truth is not None:
        out["detection_error_px"] = hypot(truth[0]-x,truth[1]-y)
    if second is None:
        second = response
    out.update(adapt=adapt,second_assumptions=vars(second),long_first=long_first)
    total_x = total_y = 0.
    try:
        for n in range(2):
            target = choose(x,y,staged=staged and not n,long_first=long_first)
            if target is None:
                break
            intermediate = abs(round(x))>60
            prior = out["stages"][0] if n and adapt else None
            image,anchor,physical,record = stage(image,anchor,target,profile,
                                                 second if n else response,prior)
            out["stages"].append(record)
            total_x += physical[0]
            total_y += physical[1]
            x,y = record["seen_offset"]
            if not intermediate:
                break
            # Re-estimate the residual after completion. The first yaw is
            # already in this image. Never subtract that command again.
            if target[1] or x*target[0]<=0 or abs(x)>=abs(out["initial"][0]):
                raise Stop("中間動作の方向または移動量が不正です。")
        out.update(status="simulated" if out["stages"] else "center",
                   final_px=hypot(x,y))
        if truth is not None:
            out["truth_error_px"] = hypot(truth[0]-total_x,truth[1]-total_y)
    except ValueError as exc:
        out["reason"] = str(exc)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="保存映像または校正図からD3→D2を仮想試験。実機出力なし。")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--chart",nargs=2,type=int,metavar=("DX","DY"))
    source.add_argument("--video",type=Path)
    p.add_argument("--start-frame",type=int,default=0)
    p.add_argument("--frames",type=int,default=120)
    p.add_argument("--profile",choices=PROFILES,default="standard")
    p.add_argument("--gain",type=float,default=.0375)
    p.add_argument("--step-change",type=int,default=0)
    p.add_argument("--staged",action="store_true",help="横61〜110pxを2段階で試算")
    p.add_argument("--adapt",action="store_true",help="同一件数の2段目に限り実移動から強度を試算")
    p.add_argument("--long-first",action="store_true",help="横90〜110pxの初段を60pxで試算")
    opts = p.parse_args(argv)
    cv.setNumThreads(2)
    try:
        response = Response(gain=opts.gain,step_change=opts.step_change)
        seed = (card_seed(*opts.chart) if opts.chart else
                movie_seed(opts.video,opts.start_frame,opts.frames))
        result = run(seed,opts.profile,response,staged=opts.staged,truth=opts.chart,
                     adapt=opts.adapt,long_first=opts.long_first)
        print(json.dumps(result,allow_nan=False,ensure_ascii=False,indent=2))
    except (OSError,ValueError,cv.error) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
