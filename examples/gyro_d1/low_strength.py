"""Horizontal response screening with interleaved no-addition button presses."""
import argparse
import csv
import re
from pathlib import Path
import time

import numpy as np

import micro
import repeat_three
from measure import assess
from review import read_groups
from response_tail import response_lines

# Positive values command camera movement to the right. Each command has
# its own label, including every zero control, even when there is no motion.
ORDER = (0, 80, -80, 40, -40, 0, 20, -20, 10, -10,
         0, -10, 10, -20, 20, 0, -40, 40, -80, 80)
IDS = tuple(f"L{i:02d}" for i in range(1, len(ORDER)+1))
COMMAND = dict(zip(IDS, ORDER))
LEVELS = (10, 20, 40, 80)
# Separate identifiers keep a second run from being paired with the
# earlier screen, which had the same number and order of button presses.
EDGE_LEVELS = (12, 14, 16, 18)
EDGE_ORDER = (0, 18, -18, 16, -16, 0, 14, -14, 12, -12,
              0, -12, 12, -14, 14, 0, -16, 16, -18, 18)
EDGE_IDS = tuple(f"T{i:02d}" for i in range(1, len(EDGE_ORDER)+1))
COMMAND.update(zip(EDGE_IDS, EDGE_ORDER))
COMMAND.update(zip(micro.IDS, micro.ORDER))
COMMAND.update(zip(repeat_three.IDS, repeat_three.ORDER))
PLANNED = {**micro.PLANNED, **dict(zip(repeat_three.IDS, repeat_three.LIMITS))}
SERIES = {"D1低強度": IDS, "D1境界": EDGE_IDS, "D1微調整": micro.IDS, "D1反復": repeat_three.IDS}


def series_ids(rows):
    ids = tuple(r["id"] for r in rows)
    if ids not in SERIES.values() or any(COMMAND[r["id"]] != r["command"] for r in rows):
        raise ValueError("Macの20試行の種類、順番、強度を確認してください。")
    return ids


def label(trial):
    cmd = COMMAND[trial]
    direction = "補正なし" if not cmd else ("右" if cmd > 0 else "左") + str(abs(cmd))
    suffix = f" {PLANNED[trial]}件" if trial in PLANNED else ""
    return f"{trial} {direction}{suffix}"


def sample(trial, frames, width):
    # Keep the signed endpoint even when it is below the normal movement
    # threshold. Decide visibility only after collecting the zero controls.
    r = assess(trial, frames, width, endpoint_only=True)
    t, x, y, q = np.array([[f.t, f.x, f.y, f.quality] for f in frames], dtype=float).T
    valid = (q >= .5) & (q <= 1) & np.isfinite([x, y, q]).all(axis=0)
    base, middle, tail = valid & (t < -.03), valid & (t >= 1.1) & (t < 1.8), valid & (t >= 1.95)
    sx = np.median(x[base]) - x if base.any() else np.full_like(x, np.nan)
    sy = y - np.median(y[base]) if base.any() else np.full_like(y, np.nan)
    trace = [(float(a), float(b) if v and np.isfinite(b) else None) for a,b,v in zip(t,sx,valid)]
    scale = width/1920.
    jitter = 0.
    if not r.reason:
        if (middle.sum() < 8 or np.ptp(t[middle]) < .35 or np.ptp(t[tail]) < .3
                or np.ptp(t[base]) < .45 or not valid.all() and np.diff(t[valid]).max() > .10):
            r.reason = "静止区間の追跡不足"
        else:
            jitter = max(np.percentile(np.abs(sx[base]), 90),
                         np.percentile(np.abs(sx[tail] - r.move), 90))
            margin = max(1.2*scale, .12*abs(r.move))
            if jitter > max(.6*scale, .05*abs(r.move)):
                r.reason = "静止区間の揺れ"
            elif (abs(np.median(sx[middle])-r.move) > margin or
                  np.percentile(np.abs(sx[middle] - r.move), 90) > 1.5*margin):
                r.reason = "中盤と終盤が不一致"
            elif (abs(r.vertical) > max(2*scale, .3*abs(r.move)) or
                  np.percentile(np.abs(sy[valid]), 95) > max(3*scale, .4*abs(r.move))):
                r.reason = "縦方向の動き"
            elif (np.percentile(sx[valid], 98) > max(0., r.move) + 1.5*margin or
                  np.percentile(sx[valid], 2) < min(0., r.move) - 1.5*margin):
                r.reason = "往復または追加の動き"
    if trial in PLANNED and not r.reason:
        # An early press can move just one pixel before the prompt. For
        # small pulses the usual 1.2 px pre-cue guard is too permissive.
        before = valid & (t < 0)
        if (np.percentile(np.abs(sx[before]), 90) > .75*scale
                or abs(sx[before][-1]) > .75*scale):
            r.reason = "合図前に動きあり"
    return dict(id=trial, command=COMMAND[trial], move=None if r.reason else r.move,
                vertical=None if r.reason else r.vertical, reason=r.reason, trace=trace,
                jitter=float(jitter), duration_ms=None, reports=None)


def parse_pi(line):
    fields = line.strip().split()
    if not fields or fields[0] not in SERIES or len(fields) != 21:
        raise ValueError("Pi終了集計の「D1低強度」「D1境界」「D1微調整」「D1反復」のいずれかの全20件を指定してください。")
    result = []
    for expected, token in zip(SERIES[fields[0]], fields[1:]):
        m = re.fullmatch(r"([LTMR][0-9]{2})=([0-9]{1,2})件/(?:(\d{1,5})ms|\?)(時間上限|中断|不足)?", token)
        limit = PLANNED.get(expected, 12)
        if not m or m[1] != expected or int(m[2]) > limit:
            raise ValueError(f"Pi試行の番号・書式が不正です。{expected}付近を確認してください。")
        count, duration = int(m[2]), int(m[3]) if m[3] else None
        reason = m[4] or ("件数不足" if count != limit else "")
        lo, hi = (1, min(130, 50*limit)) if expected in PLANNED else (80, 230)
        if not duration or not lo <= duration <= hi:
            reason = reason or "受信時刻差を確認"
        result.append((expected, count, duration, reason))
    return result


def matched_rows(rows, line):
    checks = parse_pi(line)
    if series_ids(rows) != tuple(c[0] for c in checks):
        raise ValueError("PiとMacの試験の種類が一致しません。")
    return [dict(r, reports=count, duration_ms=ms, reason=r["reason"] or flag)
            for r, (_, count, ms, flag) in zip(rows, checks)]


def summarize(rows, width, matched=False):
    ids = series_ids(rows)
    edge = ids == EDGE_IDS
    levels = EDGE_LEVELS if edge else LEVELS
    good = [r for r in rows if not r["reason"]]
    controls = [r for r in good if not r["command"]]
    lines = [("Pi集計と照合済み" if matched else "映像のみの暫定値（Pi未照合）") +
             f"　有効 {len(good)}/20　ゼロ対照 {len(controls)}/4"]
    scale = width/1920.
    threshold = None
    if len(controls) >= 3:
        worst = max(abs(r["move"]) for r in controls)
        bound = max(.75*scale, worst + .35*scale, 3*max(r["jitter"] for r in controls))
        if bound <= 2.5*scale:
            threshold = float(bound)
            lines.append(f"補正なしの最大変位 {worst:.2f}px　判定幅 ±{threshold:.2f}px")
    if threshold is None:
        lines.append("対照の不足または揺れが大きいため、低強度の判定は保留。")
    if ids in (micro.IDS, repeat_three.IDS):
        module = micro if ids == micro.IDS else repeat_three
        lines.extend(module.summarize(rows, threshold, width, matched))
        lines.extend(repeat_three.diagnostics(rows, width, threshold))
        if len(good) != len(rows):
            lines.append("除外　" + "　".join(r["id"] + " " + r["reason"] for r in rows if r["reason"]))
        return lines, threshold
    states = {}
    for level in levels:
        group = [r for r in good if abs(r["command"]) == level]
        values = [r["move"] * np.sign(r["command"]) for r in group]
        displayed = "　方向を揃えた中央値 %.2fpx" % np.median(values) if values else ""
        state = "保留"
        if len(values) == 4 and threshold is not None:
            if min(values) > threshold:
                state = "左右で再現"
            elif max(map(abs, values)) <= threshold:
                state = "判定幅内"
            else:
                state = "ばらつきあり"
        states[level] = state
        sides = ""
        if edge and threshold is not None:
            sides = "　" + micro.response_counts(group, threshold)
        lines.append(f"強度 {level}　{state}　有効 {len(group)}/4{displayed}{sides}")
    stable = [k for k in levels if all(states[j] == "左右で再現" for j in levels if j >= k)]
    if edge and any(state == "保留" for state in states.values()):
        lines.append("有効数が不足する強度があるため、連続して反応する下限の判定は保留。")
    elif stable:
        low = min(stable)
        lines.append(f"今回、これ以上の全試験強度で左右が再現した最小値は {low}。")
        if edge and low > min(levels) and all(states[j] == "判定幅内" for j in levels if j < low):
            below = max(j for j in levels if j < low)
            lines.append(f"強度 {below} は判定幅内、{low} で左右とも再現。未測定の中間値は推定していません。")
    lines.append("判定幅内には映像で区別できない小さな動きも含みます。デッドゾーンの境界や入力遅延は未確定です。")
    if len(good) != len(rows):
        lines.append("除外　" + "　".join(r["id"] + " " + r["reason"] for r in rows if r["reason"]))
    lines.extend(response_lines(rows, threshold, levels))
    return lines, threshold


def save(folder, rows, width, height, matched=False):
    from low_chart import draw_low
    lines, threshold = summarize(rows, width, matched)
    name = "matched" if matched else "measurements"
    fields = ("id", "command", "move", "vertical", "jitter", "reason", "reports", "duration_ms")
    if rows[0]["id"] in PLANNED:
        fields += ("planned_reports",) + repeat_three.FIELDS
        rows = [dict(r, planned_reports=PLANNED[r["id"]], **repeat_three.scan(r)) for r in rows]
    with (folder / (name + ".csv")).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (folder / ("matched.txt" if matched else "summary.txt")).open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    draw_low(folder, rows, lines, width, height, threshold, matched)
    return lines


def run_low(collect, source, folder, tracker_factory, tell=print, clock=time.monotonic,
            *, edge=False, short=False, three=False):
    if sum([edge, short, three]) > 1:
        raise ValueError("試験の種類を一つだけ選んでください。")
    ids = repeat_three.IDS if three else micro.IDS if short else EDGE_IDS if edge else IDS
    rows = []

    def complete(trial, frames, width):
        row = sample(trial, frames, width)
        rows.append(row)
        status = "保留（" + row["reason"] + "）" if row["reason"] else f"{row['move']:+.2f}px"
        tell(f"     {trial} 水平 {status}")

    _, (height, width), _, _ = collect(source, folder, tracker_factory, tell, clock, ids, label, complete)
    return save(folder, rows, width, height)


def replay(folder, line):
    ids = tuple(c[0] for c in parse_pi(line))
    groups, size = read_groups(folder / "frames.csv", ids, key=str)
    if tuple(groups) != ids:
        raise ValueError("Mac側の測定が途中で終了しています。")
    end = None
    rows = []
    for key, group in groups.items():
        if end is not None and group[0].pts <= end:
            raise ValueError("映像時刻が試行間で逆転しています。")
        rows.append(sample(key, group, size[0]))
        end = group[-1].pts
    return matched_rows(rows, line), size


def main():
    parser = argparse.ArgumentParser(description="PiのD1低強度・D1境界・D1微調整・D1反復のいずれかの行を標準入力から読み、Macの20試行と照合")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", action="store_true", help="別名のmatched集計を初回だけ作成")
    args = parser.parse_args()
    try:
        rows, (w, h) = replay(args.folder, input())
        if args.save:
            lines = save(args.folder, rows, w, h, matched=True)
        else:
            lines, _ = summarize(rows, w, matched=True)
        print(*lines, sep="\n")
    except (OSError, KeyError, ValueError, TypeError, EOFError, csv.Error) as exc:
        parser.error(f"照合できません。{exc}")


if __name__ == "__main__":
    main()
