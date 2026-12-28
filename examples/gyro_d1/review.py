"""Read-only replay of numeric D1 logs. No AVFoundation, images or controller."""
import argparse
import csv
import math
from pathlib import Path

from measure import CANDIDATES, Frame, ORDER, describe, evaluate, group_summary


def _optional(row, name):
    value = row.get(name)
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("照合情報が不正")
    return number


def read_groups(path, order, key=int):
    groups = {}
    shape = None
    last = None
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, strict=True):
            trial = key(row["trial"])
            size = int(row["width"]), int(row["height"])
            if shape is None:
                shape = size
            if min(size) <= 0 or size != shape:
                raise ValueError("解像度が不正または途中で変化")
            if trial != last:
                if len(groups) >= len(order) or trial != order[len(groups)]:
                    raise ValueError("試行番号の並びを確認してください")
                last = trial
                groups[trial] = []
                cue = float(row["pts_s"]) - float(row["relative_pts_s"])
            frame = Frame(float(row["pts_s"]), float(row["received_mono_s"]),
                          float(row["background_dx_px"]), float(row["background_dy_px"]),
                          float(row["quality"]), int(row["drops"]), float(row["relative_pts_s"]),
                          row.get("method", "fixed"), row.get("reason", "fixed"),
                          int(row.get("anchor_count", 0)), _optional(row, "direct_error_px"),
                          tuple(_optional(row, key) for key in CANDIDATES))
            if (not all(map(math.isfinite, (frame.pts, frame.received, frame.x, frame.y,
                                            frame.quality, frame.t))) or
                    not 0 <= frame.quality <= 1 or frame.dropped < 0 or frame.anchors < 0 or
                    abs(frame.pts - frame.t - cue) > 1e-5):
                raise ValueError("時刻・変位・品質・件数のいずれかが不正")
            groups[trial].append(frame)
    if not groups:
        raise ValueError("フレームがありません")
    return groups, shape


def review(path):
    groups, shape = read_groups(path, ORDER)
    return [evaluate(i, frames, shape[0]) for i, frames in groups.items()]


def main():
    parser = argparse.ArgumentParser(description="D1の数値を再集計。画像の再追跡・上書きなし")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        results = review(args.csv)
    except (ValueError, KeyError, OSError, csv.Error, TypeError) as exc:
        parser.error(f"CSVを読み込めません。{exc}")
    for item in results:
        print(describe(item), item.diagnostic)
        if item.note:
            print("  " + item.note)
    print(*group_summary(results), sep="\n")
    print("暫定値は倍率から除外。Pi入力からの遅延は未計測。")


if __name__ == "__main__":
    main()
