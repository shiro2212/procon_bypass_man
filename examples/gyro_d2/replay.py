"""Compare pending distance models on separate D1 numeric recordings."""
import argparse
import csv
import json
from pathlib import Path
import sys
from statistics import mean, median

from pending import Calibration, Snapshot, estimate, observed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gyro_d1"))
from latency import IDS, TRIALS, bounds, replay
from kinematics import motion
from review import read_groups


def strength(trial):
    return (240 if trial in (9, 10) else 160) * (1 if trial % 2 else -1)


def read_run(path, version):
    data = json.loads((path / "timing.json").read_text(encoding="utf8"))
    if data["version"] != version:
        raise ValueError("校正は初動試験、評価は短押し試験を使います。")
    rows, _ = replay(path)
    groups, shape = read_groups(path / "frames.csv", IDS, key=str)
    if shape != (1920, 1080):
        raise ValueError("1920×1080の試験が必要です。")
    return data, rows, groups


def fit(path):
    data, rows, groups = read_run(path, 1)
    if data["pi"]["idle_errors"]:
        raise ValueError("初回前の書込失敗がある校正データです。")
    speeds, intervals, firsts = [], [], []
    for i, trial, row in zip(IDS, TRIALS, rows):
        frames = groups[i]
        movement = motion(frames, 1920)
        if (row["reason"] or row["sync_half_ms"] > 2 or not movement
                or row["count"] != (6 if trial <= 10 else 12)
                or any(f.dropped != 0 for f in frames)):
            raise ValueError(f"{i} 校正用の試行が不完全です。")
        speeds.append(abs(movement.speed / strength(trial)))
        firsts.append(row["usb_to_capture_ms"] / 1000)
        intervals.extend(b.pts-a.pts for a,b in zip(frames, frames[1:]))
    return Calibration(median(speeds), median(firsts), median(intervals)), groups[IDS[-1]][-1].received


def evaluate(reference, test, offsets=(0, 50, 100)):
    cal, finish = fit(reference)
    data, rows, groups = read_run(test, 2)
    if finish >= groups[IDS[0]][0].received:
        raise ValueError("同一Macの連続稼働中に校正試験を先に実施してください。")
    predictions = []
    for key, trial, event, row in zip(IDS, TRIALS, data["pi"]["events"], rows):
        start = bounds(data,event["write_us"])
        stop = bounds(data,event["stop_us"])
        for ms in offsets:
            item = dict(id=key,offset=ms,early=row["early"],reason="")
            predictions.append(item)
            try:
                if row["reason"] or start[1]-start[0] > .004:
                    raise ValueError(row["reason"] or "開始時刻の不確かさが大きすぎます。")
                lo, hi = (s + ms/1000 for s in stop)
                ts, visible = observed(groups[key], lo, hi, cal.period_s)
                cmd = strength(trial)
                pred = estimate(cal, Snapshot(mean(start), mean(stop), ts, mean((lo,hi)), visible, cmd))
                # The held-out endpoint is only a scoring label.
                truth = (1 if cmd>0 else -1)*row["endpoint_px"] - visible
                item.update(visible_px=visible,actual=truth,pred=pred,
                            error={k: abs(v-truth) for k,v in pred.items()})
            except ValueError as exc:
                item["reason"] = str(exc)
    return cal, predictions, data["pi"]["idle_errors"]


def summarize(cal, results, idle_errors):
    yield "D2 水平・保存済み数値での未反映量の推定。操作出力なし。"
    if idle_errors:
        yield f"初回前USB異常 {idle_errors}件。診断用、セッション全体は保留。"
    yield (f"校正  初動 {cal.first_s*1000:.2f}ms  周期 {cal.period_s*1000:.2f}ms"
           f"  速度係数 {cal.px_per_count_s:.4f} px/s/count")
    for ms in sorted({r["offset"] for r in results}):
        rows = [r for r in results if r["offset"]==ms]
        for r in rows:
            if r["reason"]:
                yield f'{r["id"]} +{ms}ms 保留  {r["reason"]}'
        clean = [r for r in rows if not r["reason"]]
        yield f"無補正書込 +{ms}ms  有効 {len(clean)}/{len(rows)}"
        if not clean:
            continue
        for key,label in (("visible","映像のみ"),("duration","時間と既出量"),("delay","遅延と速度")):
            errors = [r["error"][key] for r in clean]
            yield (f"  {label}  平均絶対誤差 {mean(errors):.2f}px  最大 {max(errors):.2f}px"
                   f"  5px以内 {sum(e<=5 for e in errors)}/{len(errors)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("test",type=Path)
    args = parser.parse_args()
    try:
        print(*summarize(*evaluate(args.reference,args.test)),sep="\n")
    except (ValueError, TypeError, OSError, KeyError, csv.Error) as error:
        sys.exit(f"保留  {error}")
