"""Score a single offline track against sparse manual labels. No frame output."""
import argparse
import json
from math import dist
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np

from follow import Seed, forecasts, replay
import shadow


def _unique(pairs):
    if len(pairs)!=len(dict(pairs)):
        raise ValueError("目視位置のキーに重複があります。")
    return dict(pairs)


def labels(path, first, last):
    data = json.loads(path.read_text(encoding="utf-8"),object_pairs_hook=_unique)
    keys = range(first,last+1,3)
    if (not isinstance(data,dict) or last-first<12 or (last-first)%3 or
            set(data)!={str(k) for k in keys}):
        raise ValueError("最初から最後まで3枚おきの目視位置を指定してください。")
    for point in data.values():
        if point is not None and not (
                isinstance(point,list) and len(point)==2 and
                all(type(v) in (int,float) and 0<=v<lim
                    for v,lim in zip(point,(1920,1080)))):
            raise ValueError("目視位置は画面座標の配列かnullです。")
    return {k:data[str(k)] for k in keys}


def _score(pred, actual, now, dt):
    """Equivalent lag along the observed chord. Negative means ahead."""
    gap = dist(actual,now)
    lag = None
    if gap>=5:
        lag = 1000*dt*sum((a-p)*(a-b) for p,a,b in zip(pred,actual,now))/gap**2
    return dist(pred,actual),lag


def cases(rows, truth, steps, landmark=None):
    """The reference anchor supplies labels ONLY, never a tracking observation.

    The forecast of relative movement is tested by shifting the truth at the
    endpoint into the anchor's current frame of reference. Include a prediction
    even if tracking is lost BEFORE the horizon but AFTER the prediction.
    """
    if steps not in (3,6,9):
        raise ValueError("予測間隔を確認してください。")
    dt = steps/60
    by_id = {r.frame:r for r in rows}
    predictions = dict(forecasts(rows,dt))
    results = []
    for k,now in truth.items():
        target = truth.get(k+steps)
        if k<rows[0].frame+4 or now is None or target is None:
            continue
        current = by_id[k]
        delta = by_id[k+steps].pts-current.pts
        valid = (abs(delta-dt)<=.003 and all(
            .009<=by_id[j+1].pts-by_id[j].pts<=.026 and
            by_id[j+1].stop not in ("PTS間隔","同一画像","映像形式")
            for j in range(k,k+steps)))
        if landmark is not None:
            a,b = landmark[k],landmark[k+steps]
            if a is None or b is None:
                continue
            target = tuple(t-v+u for t,u,v in zip(target,a,b))
            vel = current.velocity
            pred = rail = None
            if current.center and vel is not None:
                pred = tuple(c+v*dt for c,v in zip(current.center,vel))
                # Model variant only for a horizontal shelf. Never amplify
                # small apparent velocities into motion while stopped.
                x,y = current.center
                rail = x+(vel[0]*dt if abs(vel[0])>=50 else 0.),y
            choices = (current.center,pred,rail)
        else:
            choices = predictions.get(k,(None,)*3)
        scores = tuple(_score(p,target,now,delta) if p is not None and valid else None
                       for p in choices)
        results.append((k,delta if valid else None,scores))
    return results


def stats(errors):
    if not errors:
        return "0件"
    d = [e for e,_ in errors]
    lag = [t for _,t in errors if t is not None]
    mid,p95 = np.percentile(d,[50,95])
    delay = f"{median(lag):+.1f}ms ({len(lag)}件)" if lag else "対象なし"
    return (f"{len(d)}件 中央値{mid:.2f} p95 {p95:.2f}px "
            f"5px以内{sum(e<=5 for e in d)}件 換算遅れ{delay}")


def comparison(scores, names):
    if not scores:
        return ["目視で比較できる区間なし"]
    common = [row for _,_,row in scores if all(row)]
    times = [1000*t for _,t,_ in scores if t is not None]
    timing = f" PTS差{min(times):.1f}〜{max(times):.1f}ms" if times else ""
    lines = [f"目視{len(scores)}窓 時刻除外{len(scores)-len(times)} 共通{len(common)}{timing}"]
    for j,name in enumerate(names):
        all_scores = [row[j] for _,_,row in scores if row[j] is not None]
        lines.append(f"  {name} 全採用 "+stats(all_scores))
        if len(all_scores)!=len(common):
            lines.append(f"  {name} 共通のみ "+stats([row[j] for row in common]))
    return lines


def summary(rows,truth,landmark=None):
    lost = next((r for r in rows if r.stop),None)
    known = [r for r in rows[1:] if truth.get(r.frame) is not None]
    errors = [dist(r.center,truth[r.frame]) for r in known if r.center]
    lines = [f"初期位置を除く{len(rows)-1}枚 追跡{sum(bool(r.center) for r in rows[1:])} "
             f"背景{sum(bool(r.flow) for r in rows)} 速度{sum(bool(r.velocity) for r in rows)}",
             f"停止 #{lost.frame} {lost.stop}" if lost else "区間末まで追跡",
             f"目視{len(known)}枚中 追跡{len(errors)}枚 5px以内{sum(e<=5 for e in errors)}枚"]
    if errors:
        m,p = np.percentile(errors,[50,95])
        lines.append(f"追跡の誤差 中央値{m:.2f}px p95 {p:.2f}px 最大{max(errors):.2f}px")
    work = [r.cost_ms for r in rows if r.cost_ms is not None]
    if work:
        m,p = np.percentile(work,[50,95])
        lines.append(f"追跡処理のみ 中央値{m:.2f}ms p95 {p:.2f}ms")
    for steps in (3,6,9):
        lines.append(f"画面上 {steps}F先")
        lines += comparison(cases(rows,truth,steps),("予測なし","等速","フィルタ"))
        if landmark is not None:
            lines.append(f"固定点基準 {steps}F先")
            lines += comparison(cases(rows,truth,steps,landmark),("予測なし","背景差引","水平レール"))
    lines.extend(shadow.summary(rows,truth))
    lines.extend(shadow.local_summary(rows,truth))
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description="D4 録画上の追跡と予測。実機操作・命中判定なし。")
    p.add_argument("video",type=Path)
    p.add_argument("--window",type=int,nargs=5,required=True,
                   metavar=("シーク","開始","終了","開始ms","終了ms"))
    p.add_argument("--seed",type=float,nargs=3,required=True,metavar=("X","Y","全高"))
    p.add_argument("--truth",type=Path,required=True)
    p.add_argument("--landmark",type=Path,help="同じ場面の静止物の目視位置")
    args = p.parse_args(argv)
    cv.setNumThreads(2)
    try:
        seek,first,last,t0,t1 = args.window
        rows = replay(args.video,seek,first,last,Seed(*args.seed),t0,t1)
        truth = labels(args.truth,first,last)
        landmark = labels(args.landmark,first,last) if args.landmark else None
        if landmark is not None and landmark==truth:
            raise ValueError("静止物には追跡対象とは別の位置を指定してください。")
        print("\n".join(summary(rows,truth,landmark)))
    except (OSError,ValueError,cv.error) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
