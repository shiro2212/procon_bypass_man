"""Counterfactual D2 point decisions on numeric, untrimmed horizontal logs.

Use original frame and USB times, with ideal status delivery at frame receipt,
a synthetic hold until +1.2 s, and no actuation. Never alter the trajectories.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gyro_d1"))
import latency

from point_control import Sample, Shot
from point_model import plan
from targets import PLAN, CODES


def simulate(px, frames, first, stop):
    shot = Shot((px, 0))
    release = first + 1.2
    for f in frames:
        if f.dropped or f.reason != "ok" or f.method == "lost":
            raise ValueError("背景追跡または映像の取得不良")
        now = f.received
        sample = Sample(f.pts, now, -f.x, -f.y, f.quality, f.check_px or 0.)
        state = ("idle" if now < first else "active" if now < stop
                 else "hold" if now < release else "release")
        # The old logs have the first and stop USB timestamps, but no live
        # status stream. Keep the active count at one until stop confirms it.
        status = dict(state=state, id=int(now >= first), age=0.,
                      x=shot.command[0] if now >= stop else int(now >= first),
                      y=0, trim=0, first=first if now >= first else None,
                      stop=stop if now >= stop else None,
                      release=release if now >= release else None)
        shot.update(sample, status, now)
        if shot.done:
            return shot.trim, shot.score(status)
    raise ValueError("仮の解除まで映像がありません。")


def _time(data, stamp):
    lo, hi = latency.bounds(data, stamp)
    if not 0 <= hi - lo <= .004:
        raise ValueError("時計の推定幅が片側2ms超")
    return (hi + lo) / 2


def session(mode, folder):
    data = json.loads((folder / "timing.json").read_text(encoding="utf8"))
    if (data["version"] != 2 or data["pi"]["idle_errors"] or "trim_test" in data
            or (mode == "targets") != ("targets_px" in data)
            or (mode != "targets") != ("shadow_px" in data)
            or (mode == "gate") != ("gate_test" in data)
            or mode not in ("targets", "shadow", "gate")):
        raise ValueError("試験モードまたは起動時USBの状態を確認してください。")
    rows, _ = latency.replay(folder)
    groups, size = latency.read_groups(folder / "frames.csv", latency.IDS, key=str)
    if size != (1920, 1080) or tuple(r["trial"] for r in rows) != CODES:
        raise ValueError("解像度または試行順が一致しません。")
    results = []
    for px, row, event in zip(PLAN, rows, data["pi"]["events"], strict=True):
        item = dict(mode=mode, id=row["id"], px=px, reason=row["reason"])
        results.append(item)
        if item["reason"]:
            continue
        nx, gz, _, _ = plan(px, 0)
        expected = (12 if abs(px) == 60 else 6, (240 if abs(px) == 45 else 160))
        if ((nx, abs(gz)) != expected or px * gz >= 0 or row["count"] != nx
                or row["end"] != "timeout" or not 0 <= row["sync_half_ms"] <= 2):
            item["reason"] = "初回入力の不一致または時刻照合不良"
            continue
        try:
            trim, score = simulate(px, groups[row["id"]], _time(data, event["write_us"]),
                                   _time(data, event["stop_us"]))
        except ValueError as exc:
            item["reason"] = str(exc)
            continue
        # Only here, after all decisions, compare with the original endpoint.
        remaining = px - (1 if px > 0 else -1) * row["endpoint_px"]
        item.update(trim=trim, hit=score["hit"], error=score["error"],
                    remaining=remaining, aligned=trim * remaining < 0)
    return results


def summary(items):
    valid = [i for i in items if not i["reason"]]
    sent = [i for i in valid if i["trim"]]
    hits = sum(i["hit"] for i in valid)
    aligned = sum(i["aligned"] for i in sent)
    return (f"有効 {len(valid)}/{len(items)}　元映像で保持条件内 {hits}/{len(valid)}　"
            f"微調整候補 {len(sent)}　元終点の残差と方向一致 {aligned}/{len(sent)}")


def main():
    parser = argparse.ArgumentParser(description="水平入力の保存済み数値で座標判定を再現します。")
    for name in ("targets", "shadow", "gate"):
        parser.add_argument("--" + name, type=Path, metavar="DIR")
    jobs = [(m, d) for m, d in vars(parser.parse_args()).items() if d]
    if not jobs:
        parser.error("保存済みディレクトリを指定してください。")
    print("仮想再生　水平の公称距離。Pi状態は即時、初回USBから1.2秒保持を仮定。")
    print("補正の追加はせず元の軌跡を採点。新しい実機精度・候補の効果は未測定。")
    total = []
    for mode, folder in jobs:
        try:
            items = session(mode, folder)
        except (OSError, ValueError, LookupError, TypeError) as exc:
            parser.error(str(exc))
        total.extend(items)
        for r in items:
            if r["reason"]:
                text = "保留　" + r["reason"]
            else:
                side = "なし" if not r["trim"] else "右" if r["trim"] < 0 else "左"
                text = f'保持誤差 {r["error"]:.2f}px　候補 {side}　元終点の横残差 {r["remaining"]:+.2f}px'
            print(f'{mode} {r["id"]} {r["px"]:+d}px　{text}')
        print(mode, summary(items))
    if len(jobs) > 1:
        print("全体", summary(total))


if __name__ == "__main__":
    main()
