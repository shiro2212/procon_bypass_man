"""Score a single offline track against sparse manual labels. No frame output."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from math import dist
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np

from follow import Seed, forecasts, observe, recording, replay
import shadow
from forecast import shelf_forecasts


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


def cases(rows, truth, steps, landmark=None, *, include_paired=False):
    """The reference anchor supplies labels ONLY, never a tracking observation.

    The forecast of relative movement is tested by shifting the truth at the
    endpoint into the anchor's current frame of reference. Include a prediction
    even if tracking is lost BEFORE the horizon but AFTER the prediction.
    """
    if steps not in (3,6,9):
        raise ValueError("予測間隔を確認してください。")
    dt = steps/60
    by_id = {r.frame:r for r in rows}
    predictions = dict(forecasts(rows,dt,include_paired=include_paired))
    support = dict(shelf_forecasts(rows,dt)) if landmark is not None else {}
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
            choices = (current.center,pred,rail,support.get(k))
        else:
            choices = predictions.get(k,(None,)*(6 if include_paired else 5))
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
    common = [row for _,_,row in scores if all(row[:len(names)])]
    times = [1000*t for _,t,_ in scores if t is not None]
    timing = f" PTS差{min(times):.1f}〜{max(times):.1f}ms" if times else ""
    lines = [f"目視{len(scores)}窓 時刻除外{len(scores)-len(times)} 共通{len(common)}{timing}"]
    for j,name in enumerate(names):
        all_scores = [row[j] for _,_,row in scores if row[j] is not None]
        lines.append(f"  {name} 全採用 "+stats(all_scores))
        if len(all_scores)!=len(common):
            lines.append(f"  {name} 共通のみ "+stats([row[j] for row in common]))
    return lines


def identity_check(rows,truth,other):
    """Diagnostic only. A distance alarm is not proof of an identity switch."""
    if other==truth:
        raise ValueError("比較する別個体の目視座標を確認してください。")
    visible = tracked = closer = overlap = unknown = hidden_hits = 0
    for r in rows[1:]:
        if r.frame not in truth:
            continue
        a,b = truth.get(r.frame),other.get(r.frame)
        if a is None:
            unknown += 1
            hidden_hits += int(r.center is not None)
        elif b is not None:
            if dist(a,b)<=10:
                overlap += 1
                continue
            visible += 1
            if r.center is not None:
                tracked += 1
                closer += int(dist(r.center,b)<dist(r.center,a))
    return (f"別個体との比較　追跡{tracked}/{visible}点　別個体に近い{closer}点　"
            f"中心間10px以下で比較外{overlap}点　対象中心不明時の出力{hidden_hits}/{unknown}点")


def summary(rows,truth,landmark=None,*,auto_height=False):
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
    sizes = [r.height for r in rows if r.height is not None]
    if sizes:
        outside = sum(not .70<=h/sizes[0]<=1.45 for h in sizes[1:])
        source = "初期推定" if auto_height else "初期指定"
        lines.append(f"推定全高 {source}{sizes[0]:.1f}px 最小{min(sizes):.1f}px 最大{max(sizes):.1f}px "
                     f"{source}の0.70〜1.45倍の範囲外で追跡{outside}枚")
    work = [r.cost_ms for r in rows if r.cost_ms is not None]
    if work:
        m,p = np.percentile(work,[50,95])
        lines.append(f"追跡処理のみ 中央値{m:.2f}ms p95 {p:.2f}ms")
    lines.append(f"棚脚で背景を推定 {sum(r.shelf for r in rows)}組")
    supported = any(r.shelf for r in rows)
    methods = ("予測なし","背景差引","水平レール")
    if supported:
        methods += ("棚脚と再加速",)
    for steps in (3,6,9):
        lines.append(f"画面上 {steps}F先")
        raw = cases(rows,truth,steps,include_paired=True)
        lines += comparison(raw,("予測なし","等速","フィルタ","短期減衰","加速考慮"))
        lines.append("横速度の比較（直近5枚の横移動量を前後2組に分けて推定）")
        lines += comparison([(k,t,v[4:]) for k,t,v in raw],("加速考慮","横2組"))
        if landmark is not None:
            lines.append(f"固定点基準 {steps}F先")
            fixed = cases(rows,truth,steps,landmark)
            lines += comparison(fixed,methods)
            if steps==6:
                # Use the manual landmark only for stratification AFTER scoring.
                pan = {k for k,_,_ in fixed if abs(landmark[k+steps][0]-landmark[k][0])>=30}
                lines.append("6Fで目印が横30px以上移動した区間のみ　画面上")
                lines += comparison([s for s in raw if s[0] in pan],
                                    ("予測なし","等速","フィルタ","短期減衰","加速考慮"))
                lines.append("同じ区間　固定点基準")
                lines += comparison([s for s in fixed if s[0] in pan],methods)
    lines.extend(shadow.summary(rows,truth))
    lines.extend(shadow.local_summary(rows,truth))
    return lines


@dataclass
class Starts:
    trials: int = 0
    accepted: int = 0
    finished: int = 0
    known: int = 0
    tracked: int = 0
    close: int = 0
    hidden_starts: int = 0

    def __str__(self):
        return (f"開始位置を12Fごとに変更　初期点不明で除外 {self.hidden_starts}回\n"
                f"開始 {self.accepted}/{self.trials}回　12F継続 {self.finished}/{self.trials}回\n"
                f"目視 {self.known}点　追跡 {self.tracked}点　5px以内 {self.close}点"
                "（開始不可・途中停止を分母に含む）")


def start_sweep(images,first,height,truth):
    """Independent 12-step runs. None measures the height at each fresh click."""
    if height is not None and not 60<=height<=330:
        raise ValueError("対象の初期全高は60〜330pxです。")
    result = Starts()
    window = []
    for end,sample in enumerate(images,first):
        window.append(sample)
        if len(window)<13:
            continue
        k = end-12
        start = truth[k]
        if start is None:
            result.hidden_starts += 1
        else:
            result.trials += 1
            track = observe(iter(window),k,Seed(*start,height))
            try:
                next(track)  # Only a rejected initial selection counts here.
            except ValueError:
                rows = {}
            else:
                result.accepted += 1
                rows = {row.frame:row.center for row in track}
                result.finished += int(rows[end] is not None)
            for frame in range(k+3,end+1,3):
                if truth[frame] is None:
                    continue
                result.known += 1
                if rows.get(frame) is not None:
                    result.tracked += 1
                    result.close += int(dist(rows[frame],truth[frame])<=5)
        window = [sample]
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="D4 録画上の追跡と予測。実機操作・命中判定なし。")
    p.add_argument("video",type=Path)
    p.add_argument("--window",type=int,nargs=5,required=True,
                   metavar=("シーク","開始","終了","開始ms","終了ms"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start-sweep",type=float,metavar="全高",
                      help="12Fごとに目視中心から新しく開始して採点")
    mode.add_argument("--auto-start-sweep",action="store_true",
                      help="12Fごとに目視中心を指定し、各開始画像で全高を推定して採点")
    mode.add_argument("--selection-sweep",action="store_true",
                      help="目視中心を使わずD3の静止選択とD4の移動確認を録画で比較")
    mode.add_argument("--seed",type=float,nargs=3,metavar=("X","Y","全高"))
    mode.add_argument("--click",type=float,nargs=2,metavar=("X","Y"),
                      help="指定した中心と初期画像だけから全高を推定")
    p.add_argument("--truth",type=Path,required=True)
    p.add_argument("--other",type=Path,help="近くの別個体の目視位置。採点にのみ使用")
    p.add_argument("--landmark",type=Path,help="同じ場面の静止物の目視位置")
    p.add_argument("--post-check",action="store_true",
                   help="単一追跡後に同じ録画を再読し、隣接する棚脚の変位差を採点。--landmark が必要")
    args = p.parse_args(argv)
    if args.post_check and not args.landmark:
        p.error("棚脚の比較には --landmark が必要です。")
    cv.setNumThreads(2)
    try:
        seek,first,last,t0,t1 = args.window
        truth = labels(args.truth,first,last)
        if args.start_sweep is not None or args.auto_start_sweep or args.selection_sweep:
            if args.landmark or args.other:
                p.error("開始位置の比較には目印・別個体を使いません。")
            with closing(recording(args.video,seek,first,last,t0,t1)) as images:
                if args.selection_sweep:
                    import handoff
                    result = handoff.sweep(images,first,truth)
                else:
                    result = start_sweep(images,first,args.start_sweep,truth)
            if args.auto_start_sweep:
                print("各開始画像で全高を自動推定")
            print(result)
            return
        seed = Seed(*args.click) if args.click else Seed(*args.seed)
        rows = replay(args.video,seek,first,last,seed,t0,t1)
        landmark = labels(args.landmark,first,last) if args.landmark else None
        if landmark is not None and landmark==truth:
            raise ValueError("静止物には追跡対象とは別の位置を指定してください。")
        lines = summary(rows,truth,landmark,auto_height=seed.h is None)
        if args.other:
            lines.append(identity_check(rows,truth,labels(args.other,first,last)))
        if args.post_check:
            import post_check
            with closing(recording(args.video,seek,first,last,t0,t1)) as images:
                pair = post_check.measure(images,rows)
            lines.extend(post_check.summary(rows,pair,landmark))
        print("\n".join(lines))
    except (OSError,ValueError,cv.error) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
