"""BU113 horizontal and vertical step measurement. No controller access or recording."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from chart import draw
from evidence import evidence
from kinematics import Motion, motion
from repeat import pair_mean, write_comparison

# Indices of the corresponding Pi --d0-check commands. Each cue always gets
# exactly one window, even when there is no visible response.
ORDER = (1, 2, 9, 10, 11, 12)
LABELS = ("基準", "強度1.5倍", "時間上限2倍")
PRE, POST = 0.80, 2.50
CANDIDATES = ("local_dx", "local_dy", "local_quality",
              "direct_dx", "direct_dy", "direct_quality")


@dataclass
class Frame:
    pts: float
    received: float
    x: float
    y: float
    quality: float
    dropped: int
    t: float = 0.0
    method: str = "initial"
    reason: str = "ok"
    anchors: int = 0
    check_px: float = None
    candidates: tuple = (None,) * len(CANDIDATES)


@dataclass
class Reading:
    trial: int
    reason: str = ""
    move: float = 0.0
    vertical: float = 0.0
    peak: float = 0.0
    noise: float = 0.0
    gap: float = 0.0
    good: float = 0.0
    note: str = ""
    diagnostic: str = ""
    movement: Motion = None

    @property
    def valid(self):
        return not self.reason


def assess(trial, frames, width, *, endpoint_only=False):
    """Estimate settled horizontal background displacement relative to center."""
    result = Reading(trial)
    if not frames:
        result.reason = "映像なし"
        return result
    data = np.array([[f.t, f.x, f.y, f.quality] for f in frames], dtype=float)
    t, x, y, quality = data.T
    valid = np.isfinite(data).all(axis=1) & (quality >= .5)
    result.good = float(np.mean(valid))
    base, tail = t < -.03, t >= POST - .55
    if (len(t) < 50 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or
            t[0] > -.55 or t[-1] < POST - .1):
        result.reason = "時刻・枚数不足"
        return result
    result.gap = float(np.diff(t).max() * 1000)
    tail_valid = int(np.count_nonzero(valid & tail))
    missing = Counter(f.reason for f in frames if f.quality < .5)
    ratio = f"{np.count_nonzero(valid)}/{len(t)}"
    result.diagnostic = (f"有効 {ratio}、終盤 {tail_valid}/{int(tail.sum())}、"
                         f"基準更新 {max(f.anchors for f in frames)}回")
    if missing:
        result.diagnostic += "、棄却 " + " ".join(f"{k}={v}" for k, v in missing.most_common(3))
    comparisons = [f.check_px for f in frames if f.check_px is not None]
    if comparisons:
        result.diagnostic += f"、直接照合成立 {len(comparisons)}枚（最大差 {max(comparisons):.2f}px）"
    if missing["disagreement"] >= 2:
        result.reason = "追跡方式の不一致"
        return result
    # Deliberately keep frames with weak estimates in the trace and
    # suppress ratios when reliable evidence is insufficient.
    if result.gap > 100 or frames[-1].dropped != frames[0].dropped:
        result.reason = "映像の欠落"
        return result
    if (result.good < .80 or np.count_nonzero(valid & base) < 8 or
            tail_valid < 8 or np.diff(t[valid]).max() > .18 or
            t[-1] - t[valid][-1] > .18):
        result.reason = "背景を追跡できず"
        return result
    bx, by = np.median(x[base & valid]), np.median(y[base & valid])
    # A camera turn to the right translates a static landmark to the left.
    # Positive vertical means apparent aim up (image background down).
    sx, sy = bx - x, y - by
    scale = width / 1920.0
    jitter = np.hypot(sx[valid & base], sy[valid & base])
    result.noise = float(np.percentile(jitter, 90))
    result.move = float(np.median(sx[tail & valid]))
    result.vertical = float(np.median(sy[tail & valid]))
    sign = 1 if endpoint_only or trial % 2 == 1 else -1
    aligned = sx[valid & (t >= 0)] * sign
    result.peak = float(np.percentile(aligned, 98))
    motion = sign * result.move
    floor = max(.55, 1.2 * scale, 4 * result.noise)
    residual = np.hypot(sx[tail & valid] - result.move, sy[tail & valid] - result.vertical)
    before = valid & (t < 0)
    # A change in just the last few frames can escape the baseline p90.
    if (result.noise > max(1, 2 * scale) or t[before][-1] < -.10 or
            np.hypot(sx[before][-1], sy[before][-1]) > floor):
        result.reason = "合図前に動きあり" if endpoint_only else "押下前に動きあり"
    elif endpoint_only:
        # Low-strength controls need a measured zero and a sign-independent
        # endpoint. The caller checks stability and the control noise floor.
        return result
    elif abs(motion) <= floor:
        result.reason = "変化が小さい・未検出"
    elif motion < 0:
        result.reason = "方向が逆"
    elif (np.percentile(residual, 90) > max(floor, .15 * motion) or
          np.percentile(aligned, 2) < -max(floor * 2, .25 * motion) or
          result.peak > motion + max(floor * 2, .30 * motion)):
        result.reason = "移動が安定せず"
    elif abs(result.vertical) > max(2 * scale, .35 * motion, floor):
        result.reason = "縦方向の動きが大きい"
    return result


def evaluate(trial, frames, width):
    result = assess(trial, frames, width)
    if result.valid or result.reason == "背景を追跡できず":
        result.note = evidence(frames, width, speed_only=result.valid)
    if result.valid:
        movement = motion(frames, width)
        if movement is not None and movement.speed * result.move > 0:
            result.movement = movement
            result.note = (f"映像初動 {movement.steps}区間/{movement.duration_ms:.1f}ms、"
                           f"{movement.speed:+.0f}px/s、平均{movement.per_step:+.2f}px/区間、"
                           f"初動終了から終盤まで{movement.settle_delta:+.2f}px")
    return result


def describe(result):
    direction = "右" if result.trial % 2 else "左"
    text = f"C{result.trial:02d} {direction}  "
    if result.reason:
        return text + "保留（" + result.reason + "）"
    return text + f"{result.move:+.2f}px  縦{result.vertical:+.2f}px"


def group_summary(readings):
    if tuple(v.trial for v in readings) != ORDER:
        return ["6回未完了。倍率は保留。"]
    lines, base = [], None
    for i, label in enumerate(LABELS):
        pair = readings[2*i:2*i+2]
        if not all(r.valid for r in pair):
            lines.append(f"{label}  保留")
            continue
        magnitude = pair_mean(pair)
        if magnitude is None:
            lines.append(f"{label}  左右差が大きいため倍率保留")
            continue
        if i == 0:
            base = magnitude
        ratio = f"  基準比 {magnitude / base:.2f}倍" if base else "  基準比保留"
        lines.append(f"{label}  左右の絶対値平均 {magnitude:.2f}px" + ratio)
    return lines


def checked_frame(source, previous, shape):
    pts, received, gray = source.read(timeout=2.0)
    if not np.isfinite([pts, received]).all() or (previous is not None and pts <= previous):
        raise RuntimeError("映像時刻が進みません。BU113の入力を確認してください。")
    if gray.ndim != 2 or gray.dtype != np.uint8 or (shape is not None and gray.shape != shape):
        raise RuntimeError("試験中に映像形式が変わりました。")
    return pts, received, gray


def collect(source, folder, tracker_factory, tell, clock, order, label, complete, previous=None, shape=None,
            *, vertical=False, observe=None):
    # Camera PTS are used within each cue. The Mac prompt does not identify
    # a Pi input time and is never used as a latency measurement.
    post, release_at = (4., 1.55) if vertical else (POST, .85)
    first, _, image = checked_frame(source, previous, shape)
    shape = image.shape
    height, width = shape
    last = first
    tell(f"[D1] BU113 {width}×{height}。平置きで待機。緑の「押す」で1回ずつ。")
    rate = []
    while last - first < 1.5:
        pts, _, image = checked_frame(source, last, shape)
        rate.append(pts - last)
        last = pts
    period = float(np.median(rate))
    if not .002 <= period <= .055:
        raise RuntimeError("映像の更新頻度が不足しています。")
    tell(f"[D1] 映像の時刻差の中央値 {period * 1000:.2f}ms。静止した背景の線を追跡します。")
    groups = []
    with (folder / "frames.csv").open("x", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["trial", "width", "height", "pts_s", "received_mono_s", "cue_mono_s",
                         "relative_pts_s", "background_dx_px", "background_dy_px", "quality", "drops",
                         "method", "reason", "anchor_count", "direct_error_px", *CANDIDATES])
        for number, trial in enumerate(order, 1):
            # Do not print a second, number-bearing cue just before a V press.
            if not vertical:
                tell(f"[D1] {number}/{len(order)}  {label(trial)}  待機")
            # Each trial has its own independent starting frame to avoid drift across
            # trials. Discard no frames between this reference and the tail.
            start, received, image = checked_frame(source, last, shape)
            last = start
            tracker = tracker_factory(image)
            if not getattr(tracker, "usable", True):
                raise RuntimeError("背景を区別できません。繰り返し模様を避け、左右に異なる柱や壁を入れてください。")
            frames = [Frame(start, received, 0, 0, 1, source.dropped)]
            cue_pts = None
            released = False
            audit = getattr(tracker, "audit_reference", None) if vertical else None
            last_probe = -float("inf")
            while cue_pts is None or last - cue_pts < post:
                pts, received, image = checked_frame(source, last, shape)
                last = pts
                dx, dy, q = tracker.measure(image)
                # Log extra direct-reference estimates only during stable parts
                # of the vertical experiment. Never replace a tracking result.
                if audit is not None and pts - last_probe >= .12:
                    rel = pts - cue_pts if cue_pts is not None else None
                    if (rel is None and pts-start <= .70 or
                            rel is not None and (.90 <= rel <= 1.35 or rel >= 3.40)):
                        audit(image)
                        last_probe = pts
                frames.append(Frame(pts, received, dx, dy, q, source.dropped,
                                    method=getattr(tracker, "method", "fixed"),
                                    reason=getattr(tracker, "reason", "ok" if q >= .5 else "fixed"),
                                    anchors=getattr(tracker, "steps", 0),
                                    check_px=getattr(tracker, "check_px", None),
                                    candidates=tuple(getattr(tracker, key, None) for key in CANDIDATES)))
                if cue_pts is None and last - start >= PRE:
                    if sum(f.quality >= .5 for f in frames) < .80 * len(frames):
                        raise RuntimeError("背景の特徴が不足。壁や床の模様が左右にある構図でやり直してください。")
                    if clock() - received > .20:
                        raise RuntimeError("映像の処理が追いつきません。ほかの録画アプリを終了してください。")
                    cue_pts = pts
                    cue_mono = clock()
                    instruction = f"十字キー右を押し続ける　{label(trial)}" if vertical else "十字キー右を1回、約0.4秒で離す"
                    tell(f"\033[1;32m  ▶ 押す  {number}/{len(order)}　{instruction}\033[0m")
                elif cue_pts is not None and not released and last - cue_pts >= release_at:
                    if vertical:
                        tell("\033[1;33m  ■ 離す　次の緑の合図まで待機\033[0m")
                        if clock() - received > .20 or last - cue_pts > release_at + .15:
                            raise RuntimeError("離す合図が遅れました。")
                    else:
                        tell("     離して待機")
                    released = True
                if observe is not None and cue_pts is not None:
                    observe(trial,frames,cue_pts)
            for f in frames:
                f.t = f.pts - cue_pts
                writer.writerow([trial, width, height, f.pts, f.received, cue_mono, f.t,
                                 f.x, f.y, f.quality, f.dropped, f.method, f.reason, f.anchors, f.check_px,
                                 *f.candidates])
            fp.flush()
            groups.append(frames)
            complete(trial, frames, width)
    return groups, shape, period, last


def _block(source, folder, tracker_factory, tell, clock, previous=None, shape=None):
    readings = []

    def label(trial):
        return LABELS[ORDER.index(trial)//2] + ("  右" if trial % 2 else "  左")

    def complete(trial, frames, width):
        result = evaluate(trial, frames, width)
        readings.append(result)
        tell("     " + describe(result) + "  " + result.diagnostic)
        if result.note:
            tell("     " + result.note)

    groups, shape, period, last = collect(source, folder, tracker_factory, tell, clock,
                                          ORDER, label, complete, previous, shape)
    height, width = shape
    totals = group_summary(readings)
    draw(folder, groups, LABELS, readings, totals, f"{width}×{height}")
    lines = [f"D1 水平移動  {width}×{height}  映像PTS間隔中央値 {1000 * period:.2f}ms",
             *map(describe, readings), *totals,
             f"取得側の破棄 {source.dropped} 件  窓内最大PTS間隔 {max(r.gap for r in readings):.1f}ms",
             "画面の背景移動から推定。各方向1回。Piの入力時刻・遅延は未計測。",
             *[f"C{r.trial:02d} {r.diagnostic} {r.note}".strip() for r in readings]]
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines, readings, last, shape


def run(source, folder, tracker_factory, tell=print, clock=time.monotonic, repeat=False):
    if not repeat:
        return _block(source, folder, tracker_factory, tell, clock)[0]
    blocks = []
    previous = shape = None
    for i in (1, 2):
        dest = folder / f"round-{i}"
        dest.mkdir(mode=0o700)
        tell(f"[D1] {i}周目/2　C01から6回。緑の合図まで押さずに待機。")
        _, readings, previous, shape = _block(source, dest, tracker_factory, tell, clock, previous, shape)
        blocks.append(readings)
    return write_comparison(folder, blocks, ORDER, LABELS, shape, source.dropped)


def main():
    parser = argparse.ArgumentParser(description="BU113で水平と縦の移動を評価")
    parser.add_argument("--live", action="store_true", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--low-strength", action="store_true", help="低強度とゼロ対照を20回測定")
    modes.add_argument("--repeat", action="store_true", help="6回を2周。計12回の再現性を測定")
    modes.add_argument("--threshold", action="store_true", help="強度12〜18とゼロ対照を20回測定")
    modes.add_argument("--micro", action="store_true", help="強度20で1〜4件の短い水平入力を測定")
    modes.add_argument("--repeat-three", action="store_true", help="強度20・3件固定で左右各8回と対照4回")
    modes.add_argument("--vertical", action="store_true", help="縦12回。保持中の高さと解除後の残りを計測")
    args = parser.parse_args()
    screening = args.low_strength or args.threshold or args.micro or args.repeat_three
    import cv2
    from capture import LiveCapture
    from adaptive import AdaptiveTracker
    cv2.setNumThreads(2)
    print("[D1] 背景追跡 v2.1。BU113のゲーム映像のみを解析。動画・音声は保存しません。")
    if args.vertical:
        from vertical import run_vertical
        print("縦12回。Piの --vertical を起動し、2秒静置後のV01の案内を待ってください。")
        print("緑の「押す」で十字キー右を押し続け、黄色の「離す」で離します。補正なしでも同じ操作です。")
        print("緑1回につき押下は1回。早く離しても押し直さず次の緑を待ちます。")
        print("合図が止まったらすぐに離し、両方でCtrl+C。")
    elif screening:
        from low_strength import run_low
        if args.repeat_three:
            mode, marker = "反復20回。Piの --repeat-three", "D1反復"
        elif args.micro:
            mode, marker = "微調整20回。Piの --micro", "D1微調整"
        elif args.threshold:
            mode, marker = "境界20回。Piの --threshold", "D1境界"
        else:
            mode, marker = "低強度20回。Piの --low-strength", "D1低強度"
        print(mode + " を起動し、2秒静置後の案内を待ってください。")
        print("ゼロ対照を含め毎回同じ十字キー右を1回。ほとんど動かなくても追加で押さないでください。")
    else:
        print("Piで --horizontal を起動。")
    print("キャラを静止させ、模様のある壁や柱を画面左右に入れてください。")
    if args.repeat:
        print("6回を2周、計12回。1周目の終了後もPiはそのまま、Macの次の合図まで待ちます。")
    input("プロコンを平置きし、十字キー右にはまだ触れず、MacのReturnキーで開始します。")
    with LiveCapture() as source:
        root = Path.home() / "pbm-gyro-logs"
        root.mkdir(mode=0o700, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("d1-%Y%m%d-%H%M%S-"), dir=root))
        print("[D1] 数値の保存先", folder)
        def tell(text):
            print(text, flush=True)

        if args.vertical:
            lines = run_vertical(collect, source, folder, AdaptiveTracker, tell, time.monotonic)
        elif screening:
            lines = run_low(collect, source, folder, AdaptiveTracker, tell, time.monotonic,
                            edge=args.threshold, short=args.micro, three=args.repeat_three)
        else:
            lines = run(source, folder, AdaptiveTracker, tell=tell, repeat=args.repeat)
    print("\n" + "\n".join(lines))
    print("[D1] グラフ", folder / "report.html")
    if args.vertical:
        print("[D1] 十字キーを離してPiでCtrl+C。終了集計の「D1縦」行を確認してください。")
    elif screening:
        print(f"[D1] 十字キーを離してPiでCtrl+C。終了集計の「{marker}」行を確認してください。")
    else:
        print("[D1] Pi側でCtrl+C。Piの番号と件数が一致するかも確認してください。")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\n[D1] 中止。Pi側も十字キーを離しCtrl+C。")
    except (OSError, ValueError, RuntimeError, ImportError, TimeoutError) as exc:
        sys.exit(f"[D1] {exc}\nPi側も十字キーを離しCtrl+C。再試験は必ず1回目から。")
