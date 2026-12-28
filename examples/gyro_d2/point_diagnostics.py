"""Read-only D2 diagnostics. No camera, SSH, controller or log writes.

Run with a session directory, one trial directory or its point.json file.
Only replayed numerical observations are used. A usable hold window never
promotes an interrupted or provisional trial into a completed measurement.
"""
import argparse
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import median

from point_control import EVAL_END, EVAL_START, Sample, Shot, metrics


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(n):
    return type(n) in (int, float) and isfinite(n)


def _status(s, prev, now, shot):
    """Check transport invariants not covered by Shot's decision replay."""
    times = ("first", "last", "stop", "release", "trim_time")
    _need(isinstance(s, dict)
          and all(type(s[k]) is int for k in ("startup", "id", "x", "y", "trim"))
          and 0 <= s["startup"] <= 3 and s["trim"] in (-60, 0, 60)
          and _number(s["age"]) and _number(s["seen"]) and s["seen"] > 0
          and -.00001 <= now-s["age"]-s["seen"] <= .005
          and all(s[k] is None or (_number(s[k]) and 0 < s[k] <= s["seen"]) for k in times),
          "Pi応答の数値・時刻が不正")
    if prev:
        _need(s["startup"] == prev["startup"] and s["seen"] >= prev["seen"]
              and s["x"] >= prev["x"] and s["y"] >= prev["y"]
              and all(prev[k] is None or s[k] == prev[k] for k in times if k != "last")
              and (prev["last"] is None or s["last"] >= prev["last"]),
              "Piの書込件数・時刻が逆行または変化")
        _need(all(s[k] == prev[k] or s[k] > prev["seen"] for k in times)
              and ((s["last"] == prev["last"]) == ((s["x"], s["y"]) == (prev["x"], prev["y"]))),
              "新しいPi書込と応答時刻が不一致")
    if s["state"] == "idle":
        _need(not (s["x"] or s["y"] or s["trim"]) and all(s[k] is None for k in times),
              "待機中の書込記録が不正")
        return
    nx, _, ny, _ = shot.command
    step = max(s["x"], s["y"])
    _need(step > 0 and (s["x"], s["y"]) == (min(nx, step), min(ny, step))
          and s["first"] <= s["last"] and (step == 1) == (s["first"] == s["last"])
          and s["last"]-s["first"] < max(nx, ny)*.015
          and (s["state"] == "release") == (s["release"] is not None),
          "初回書込の件数・時刻が不正")
    if s["state"] == "active":
        _need(s["stop"] is None and s["seen"] == s["last"], "初回移動中の記録が不正")
    else:
        _need(s["last"] < s["stop"] and (s["release"] is None or s["stop"] < s["release"]),
              "保持の開始・終了が不正")
    _need(bool(s["trim"]) == (s["trim_time"] is not None), "微調整時刻が不正")
    if s["trim"]:
        _need(shot.trim_request is not None and s["trim"] == shot.trim
              and -.005 <= s["trim_time"]-shot.trim_request <= .055
              and s["trim_time"] >= s["stop"]+.15, "微調整の方向・時刻が不一致")


def _rebuild(record, shot):
    _need(isinstance(record["command"], (tuple, list)) and all(type(n) is int for n in record["command"])
          and tuple(record["command"]) == shot.command, "目標と初回指示が不一致")
    rows = record["rows"]
    _need(isinstance(rows, (tuple, list)) and rows, "有効な映像の記録なし")
    cap = record["capture"]
    baseline = cap["drops_before_tracking"]
    _need(type(baseline) is int and baseline >= 0
          and all(type(n) is int and n == baseline for n in
                  (cap["drops_total"], record.get("drops_at_stop", baseline)))
          and "bad_shape" not in cap and .015 <= cap["interval_ms"]/1000 <= .018,
          "追跡中の欠落・解像度または映像間隔が不正")
    prev, previous_now, before, score = None, 0, None, None
    for i, (frame, s, now, label, pulse) in enumerate(rows):
        _need(len(frame) == 6 and all(_number(n) for n in frame)
              and _number(now) and now > previous_now
              and (pulse is None or type(pulse) is int), "映像の数値・判定時刻が不正")
        _status(s, prev, now, shot)
        _need(shot.update(Sample(*frame), s, now) == (label, pulse), "再計算した指示と記録が不一致")
        if pulse:
            # The decision frame precedes the write. Never use future frames
            # to reconstruct the rolling median on which the request relied.
            recent = rows[i-5:i+1]
            _need(len(recent) == 6 and all(r[1]["state"] == "hold" for r in recent),
                  "微調整前の保持応答が不足")
            x, y = map(median, zip(*(shot.position(f) for f in shot.frames[-6:])))
            dx, dy = shot.target[0]-x, shot.target[1]-y
            before = dict(x=x, y=y, dx=dx, dy=dy, error=hypot(dx,dy), frames=6,
                          request_ms=round((frame[1]-shot.first)*1000, 1))
        prev, previous_now = s, now
    _need(shot.done == record["complete"], "完了状態と解除記録が不一致")
    if shot.done:
        _need("failure" not in record and "pi_abort" not in record, "完了試行に中断記録あり")
        score = shot.score(prev)
        _need(record.get("score") == score, "記録された採点と再計算が不一致")
    else:
        _need("score" not in record, "中断試行に採点記録あり")
        # The rejected status is not an accepted sample. If it follows hold
        # evidence it must still describe a later event on the same trial.
        if "pi_abort" in record and shot.stop is not None:
            abort = record["pi_abort"]
            reported = abort["seen"] + abort["age"]
            _need(abort["state"] == "aborted" and abort["id"] == shot.trial
                  and reported >= previous_now and -.005 <= abort["age"] <= .100
                  and abort["seen"] > prev["seen"] and type(abort["abort_seq"]) is int
                  and abort["abort_seq"] > 0 and isinstance(abort["abort_event"], str),
                  "Piの中断記録と保持応答が不一致")
            _status(abort, prev, reported, shot)
    return before, score


def _hold(rows, shot):
    _need(shot.first is not None, "初回書込を確認できず")
    _need(shot.stop is not None, "初回補正後の保持を確認できず")
    _need(shot.frames[-1].received-shot.first >= EVAL_END, "950msまでの観測が不足")
    trace = []
    last_hold = 0
    for f, (_, s, *_) in zip(shot.frames, rows):
        if s["state"] == "hold":
            last_hold = s["seen"]
        dt = f.received-shot.first
        if 0 <= dt <= EVAL_END:
            if dt >= EVAL_START:
                _need(s["state"] == "hold" and s["trim"] == shot.trim,
                      "保持区間の押下または微調整書込が未確認")
            trace.append((dt, *shot.position(f)))
    _need(trace and last_hold >= shot.first+trace[-1][0], "区間内の最終映像まで保持応答が届いていない")
    return metrics(shot.target, trace)


def diagnose(record):
    """Return observations, not a new pass/fail. Both dx,dy = target - measured.

    valid concerns only the 700-950ms window. A separately observed six-frame
    pre_trim can still be available when that window is too short.
    """
    result = dict(diagnostic_only=True, trial=None, target=None, profile=None,
                  verdict="INVALID", valid=False, reason="",
                  startup=None, trim_requested=None, trim_written=None,
                  hold=None, pre_trim=None)
    try:
        _need(isinstance(record, dict) and type(record.get("version")) is int
              and record["version"] == 1 and type(record["complete"]) is bool,
              "座標試験の形式が不正")
        profile = record.get("profile", "standard")
        shot = Shot(tuple(record["target"]), record.get("trial", 1), profile)
        result.update(trial=shot.trial, target=shot.target, profile=profile)
        if not record["complete"]:
            result["verdict"] = "ABORT"
        before, score = _rebuild(record, shot)
        rows = record["rows"]
        last = rows[-1][1]
        result.update(startup=last["startup"], trim_requested=shot.trim,
                      trim_written=last["trim"], pre_trim=before)
        if shot.done:
            result["verdict"] = ("CHECK" if last["startup"] or shot.trim != last["trim"]
                                 else "INSIDE" if score["hit"] else "OUTSIDE")
        hold = _hold(rows, shot)
        result.update(valid=True, hold=hold, reason="保持区間のみの参考値")
    except ValueError as exc:
        result["reason"] = str(exc)
    except (KeyError, TypeError, IndexError, OverflowError):
        result["reason"] = "記録の欠落または型の不一致"
    return result


def read(path):
    """Read a session, a trial directory or one point.json. No other files."""
    if path.is_file():
        files = [path]
    elif (path/"point.json").is_file():
        files = [path/"point.json"]
    else:
        files = [p/"point.json" for p in sorted(path.glob("[0-9][0-9][0-9][0-9]"))]
    _need(files, "座標試験の記録がありません。")
    for file in files:
        record = json.loads(file.read_text(encoding="utf8"))
        item = diagnose(record)
        if file.parent.name.isdecimal() and item["trial"] != int(file.parent.name):
            item.update(valid=False, reason="試行番号がフォルダーと不一致", hold=None, pre_trim=None)
        yield item


def describe(item):
    title = (f"#{item['trial']} {item['verdict']} {item['profile']} "
             f"目標{item['target']}  {item['reason']}")
    if item["startup"]:
        title += f"  起動時USB異常{item['startup']}件"
    for key, label in (("pre_trim","微調整要求前"), ("hold","保持中")):
        v = item[key]
        if v is None:
            continue
        title += (f"\n  {label} ({v['x']:+.2f},{v['y']:+.2f})"
                  f" 残差({v['dx']:+.2f},{v['dy']:+.2f}) 誤差{v['error']:.2f}px")
        if key == "hold":
            arrival = "未確認" if v["arrival_ms"] is None else f"{v['arrival_ms']:.1f}ms"
            title += f" 5px以内{v['inside']}/{v['frames']}枚 到達{arrival}"
    return title


def main(argv=None):
    parser = argparse.ArgumentParser(description="D2の保持と微調整を数値ログのみで再計算します。")
    parser.add_argument("path", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = list(read(args.path))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    else:
        print("診断専用。正式判定は変更しません。右・下が正、残差は目標−移動量。")
        print("初回USB書込後700〜950msを評価。到達は半径5px内に100ms以上続いた最初の受信時刻。")
        for item in rows:
            print(describe(item))


if __name__ == "__main__":
    main()
