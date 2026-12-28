"""One read-only pass over local development inputs. No camera, Pi or output files.

The three sources have different evidence: the replayed D2 log is an
observation, a saved movie can seed a simulation, and only manually labeled
stills support a detector score. Never treat the movie as a response log.
"""
import argparse
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median
import subprocess
import sys
import zipfile

import cv2 as cv
import numpy as np

from balloon import detect
from evaluate import FrameScore, frames, match, read_labels
from rehearse import movie_seed, run
from scan import inspect_window
from click_lock import History
from side_probe import side_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"gyro_d2"))
from point_diagnostics import read
from point_model import PROFILES


def point_rows(root):
    """Only D2's exact session layout. Skip links. Isolate malformed trials."""
    for session in sorted(root.glob("d2-point-*")):
        if session.is_symlink() or not session.is_dir():
            continue
        children = sorted(session.glob("[0-9][0-9][0-9][0-9]"))
        for folder in [session, *children]:
            path = folder/"point.json"
            if folder.is_symlink() or path.is_symlink() or not path.is_file():
                continue
            try:
                item, = read(path)
                if folder != session and item["trial"] != int(folder.name):
                    raise ValueError
            except (OSError, ValueError, TypeError, LookupError, ArithmeticError):
                item = dict(verdict="INVALID", valid=False, profile=None)
            yield item


def point_lines(root):
    rows = list(point_rows(root))
    c = Counter(r["verdict"] for r in rows)
    lines = [f"D2 座標ログ {len(rows)}件　範囲内 {c['INSIDE']}　範囲外 {c['OUTSIDE']}　"
             f"参考 {c['CHECK']}　中断 {c['ABORT']}　形式・照合不良 {c['INVALID']}"]
    if not rows:
        return lines
    lines.append("D2 診断限定。初回USB書込後700〜950ms。残差は目標−移動量。参考・中断は採点に加えません。")
    for profile in PROFILES:
        observations = [r for r in rows if r["valid"] and r["profile"] == profile]
        for heading, verdicts in (("採点", ("INSIDE", "OUTSIDE")), ("参考", ("CHECK",)), ("中断", ("ABORT",))):
            group = [r for r in observations if r["verdict"] in verdicts]
            if not group:
                continue
            holds = [r["hold"] for r in group]
            err = median(h["error"] for h in holds)
            x, y = (median(h[k] for h in holds) for k in ("dx","dy"))
            lines.append(f"  {profile} {heading}の保持 {len(group)}件　"
                         f"誤差中央値 {err:.2f}px　残差中央値 X{x:+.2f} Y{y:+.2f}px")
            pairs = [(r["pre_trim"]["error"], r["hold"]["error"]) for r in group
                     if r["pre_trim"] and r["trim_written"] == r["trim_requested"]]
            if pairs:
                lines.append(f"    横微調整を確認 {len(pairs)}件　"
                             f"要求前→保持で誤差減少 {sum(b<a for a,b in pairs)}件　"
                             f"差の中央値 {median(b-a for a,b in pairs):+.2f}px")
    return lines


def score_views(source, label_path, *, compare=False):
    """Use identical frames, labels, matching gates and scales across methods."""
    labels = read_labels(label_path)
    variants = {"基本": [], "中心補正": [], "中心補正＋横向き": []}
    if compare:
        from geometry import align, bounded
        from shape_probe import shape_candidates
        variants.update({"輪郭・上限4px": [], "両側の輪郭": [], "輪郭＋横向き": [], "輪郭＋横向き＋形状": []})
    for index, image in frames(source, labels):
        if image.shape[:2] != (1080,1920):
            image = cv.resize(image, (1920,1080))
        peak, refined = ([b for b in detect(image,refine=flag) if b.score >= .70]
                         for flag in (False, True))
        extra = list(side_candidates(image, refined))
        cases = [peak, refined, refined+extra]
        if compare:
            # Keep the supplementary detections fixed across center estimators.
            aligned = [align(image,b) for b in refined]
            more = list(shape_candidates(image, refined+extra))
            limited = [d for b,q in zip(refined,aligned) if (d := bounded(b,q)) is not None]
            cases.extend([limited, aligned, aligned+extra, aligned+extra+more])
        for out, boxes in zip(variants.values(), cases):
            truth = labels[index]
            errors = match(truth, [(b.x,b.y,b.h) for b in boxes])
            out.append(FrameScore(index, errors, len(boxes)-len(errors), len(truth)-len(errors)))
    return variants


def score_lines(variants):
    lines = ["D3 正解付きの開発画像。中心5px以内の分母は見逃しも含む全正解です。"]
    for name, rows in variants.items():
        errors = [e for r in rows for e in r.errors]
        fp, fn = sum(r.fp for r in rows), sum(r.fn for r in rows)
        negative = [r for r in rows if not r.errors and not r.fn]
        n = len(errors)+fn
        inside = f"{sum(e<=5 for e in errors)}/{n}" if n else "対象なし"
        mid = f"{median(errors):.2f}px" if errors else "—"
        p95 = f"{np.percentile(errors,95):.2f}px" if errors else "—"
        lines.append(f"  {name} {len(rows)}枚　TP={len(errors)} FP={fp} FN={fn}　"
                     f"5px以内 {inside}　中心誤差中央値 {mid}　p95 {p95}　"
                     f"負例 {len(negative)}枚中 誤検出あり {sum(r.fp>0 for r in negative)}枚")
    return lines


def inspect_both(stream, fps, start):
    """Feed one decode to two independent selectors, each reset per window.

    The original selector can block before the end of the window. The click
    picker still needs every remaining frame, including its unmodified PTS.
    """
    history = History()
    first, count = None, 0

    def paired():
        nonlocal first, count
        for pts, image in stream:
            candidates = history.feed(pts, image)
            if first is None:
                for candidate in candidates:
                    if candidate.state == "PICK":
                        b = candidate.box
                        first = dict(frame=start+count, dx=round(b.x-960,2), dy=round(b.y-540,2))
                        break
            count += 1
            yield pts, image

    pairs = paired()
    original = inspect_window(pairs, fps)
    for _ in pairs:
        pass
    return count, dict(start=start, pick=first, **original)


def scan(video, start, windows):
    """Compare against scan.inspect_window on the same complete windows."""
    path = Path(video).expanduser().resolve()
    if (not path.is_file() or path.suffix.lower() not in (".mp4",".mov",".mkv",".avi",".m4v")
            or start<0 or not 1<=windows<=1800):
        raise ValueError("ローカル動画と区間指定を確認してください。")
    cap = cv.VideoCapture(str(path))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not 10<=fps<=240:
            raise ValueError("動画またはフレームレートを確認してください。")
        if start and (not cap.set(cv.CAP_PROP_POS_FRAMES,start)
                      or not abs(cap.get(cv.CAP_PROP_POS_FRAMES)-start)<=.5):
            raise ValueError("開始フレームを確認できません。")
        length = max(7, ceil(.4*fps))

        def block():
            for _ in range(length):
                ok, image = cap.read()
                if not ok:
                    return
                yield cap.get(cv.CAP_PROP_POS_MSEC)/1000, image

        rows = []
        for n in range(windows):
            count, row = inspect_both(block(), fps, start+n*length)
            if count != length:
                break
            rows.append(row)
    finally:
        cap.release()
    if not rows:
        raise ValueError("区間1つ分の映像を取得できません。")
    return dict(window_frames=length, complete_windows=len(rows), fps=fps,
                counts=Counter(row["state"] for row in rows), rows=rows)


def movie_lines(video, start, windows, examples):
    """Choose the first windows by time, before observing either D2 result."""
    result = scan(video, start, windows)
    counts = result["counts"]
    names = dict(one="1段", two="2段", center="中央", outside="範囲外", blocked="停止",
                 short="短い", empty="未確定")
    total = result["complete_windows"]
    picks = [r["pick"] for r in result["rows"] if r["pick"]]
    lines = [f"D3 約0.4秒の独立区間 {total}/{windows}　{result['fps']:.2f}fps",
             "  従来の静止区間検出（確定後100ms以上）　"
             + "　".join(f"{title} {counts.get(key,0)}" for key,title in names.items()),
             f"  クリック判定でPICKが1回以上 {len(picks)}/{total}区間（{len(picks)/total:.1%}）"
             "　実機と同じ時刻条件で区間ごとに再確認",
             "D3 静止候補の抽出数。録画に正解座標がないため、検出精度・実機到達率は採点しません。"]
    if not .015 <= 1/result["fps"] <= .018:
        lines.append("注意　約60fps以外の録画です。PICKの有無は実機と直接比較できません。")
    for pick in picks[:3]:
        lines.append(f"  初回PICK フレーム #{pick['frame']}　X{pick['dx']:+.2f} Y{pick['dy']:+.2f}px")
    selected = [r for r in result["rows"] if r["state"] in ("one","two")]
    if selected and examples:
        lines.append("D2 従来の静止区間の初回確定画像を仮想移動。検出中心からの推定残差。2段は模擬専用。")
    for r in selected[:examples]:
        start = r["start"]
        prefix = f"  #{start} {names[r['state']]}　安定 {r['stable_ms']:.0f}ms"
        try:
            seed = movie_seed(video, start, result["window_frames"])
            details = []
            for profile in PROFILES:
                row = run(seed, profile, staged=True, long_first=True)
                err = row["final_px"]
                outcome = f"{err:.2f}px" if err is not None else "停止"
                details.append(f"{profile} {outcome}")
            lines.append(prefix+"　"+"　".join(details))
        except (ValueError, OSError, cv.error):
            lines.append(prefix+"　再確認不可")
    return lines


def pick_movie():
    if sys.platform != "darwin":
        raise ValueError
    # Fixed AppleScript. Never pass a filename to a shell or evaluate it as code.
    script = ('POSIX path of (choose file with prompt '
              '"試し撃ちの開発用録画を選択。独立評価用の動画は使用しません。")')
    proc = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True)
    if proc.returncode or not proc.stdout.strip():
        raise ValueError
    return Path(proc.stdout.rstrip("\n"))


def main(argv=None):
    p = argparse.ArgumentParser(description="保存済みD2・D3の端末内診断。映像の保存・送信や機器の操作なし。")
    movie = p.add_mutually_exclusive_group()
    movie.add_argument("--video", type=Path, help="試し撃ちの開発用動画（1920×1080）")
    movie.add_argument("--pick", action="store_true", help="Macで開発用動画を選択")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--windows", type=int, default=50, help="約0.4秒ごとの調査区間数")
    p.add_argument("--examples", type=int, default=3, help="仮想移動を比較する先頭の候補数（0〜10）")
    p.add_argument("--source", type=Path, help="正解付きの画像ディレクトリまたはZIP")
    p.add_argument("--labels", type=Path, help="開発用の目視正解JSON")
    p.add_argument("--compare", action="store_true", help="正解付き画像で輪郭補正と形状候補も比較")
    p.add_argument("--logs", type=Path, default=Path.home()/"pbm-gyro-logs")
    args = p.parse_args(argv)
    if args.compare and not args.labels:
        p.error("--compare には --source と --labels が必要です。")
    if bool(args.source) != bool(args.labels):
        p.error("--source と --labels は組み合わせて指定してください。")
    if args.start_frame<0 or not 1<=args.windows<=1800 or not 0<=args.examples<=10:
        p.error("開始は0以上、区間数は1〜1800、比較候補数は0〜10です。")
    cv.setNumThreads(2)
    errors = 0
    try:
        print(*point_lines(args.logs.expanduser()), sep="\n")
    except OSError:
        print("D2 ログを確認できません。")
        errors += 1
    if args.source:
        try:
            rows = score_views(args.source.expanduser(), args.labels.expanduser(), compare=args.compare)
            print(*score_lines(rows), sep="\n")
        except (ValueError, OSError, RuntimeError, EOFError, cv.error, zipfile.BadZipFile):
            print("D3 正解付き画像を採点できません。画像と正解JSONの対応を確認してください。")
            errors += 1
    if args.pick or args.video:
        try:
            video = pick_movie() if args.pick else args.video
            print("D3 録画を確認中。入力送信なし。", flush=True)
            print(*movie_lines(video,args.start_frame,args.windows,args.examples), sep="\n")
        except (ValueError, OSError, cv.error):
            print("D3 動画は未評価。選択・解像度・開始位置を確認してください。")
            errors += 1
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
