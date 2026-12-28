"""Find independent stationary segments in one local recording.

Segment resets apply only to separate offline observations. No target may
be replaced inside a segment. Store frame numbers and counts, never pixels.
"""
import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path

import cv2 as cv

from observe import Observer
from rehearse import choose, Stop


def inspect_window(frames, fps):
    """Require at least 100ms of continued lock after initial confirmation."""
    observer = Observer(1920,1080,fps,refine=True)
    first = last = target = None
    for pts,image in frames:
        _,selection,_ = observer.step(image,pts)
        if selection.state == "blocked":
            return dict(state="blocked",reason=selection.reason)
        if selection.target is not None:
            if first is None:
                first = pts
            last = pts
            target = selection.target
    if target is None:
        return dict(state="empty")
    if last-first < .100-1e-6:
        return dict(state="short")
    dx,dy = target.x-960,target.y-540
    item = dict(dx=round(dx,2),dy=round(dy,2),stable_ms=round((last-first)*1000,2))
    try:
        proposal = choose(dx,dy,staged=True)
    except Stop:
        return dict(item,state="outside")
    state = "center" if not proposal else "two" if abs(round(dx))>60 else "one"
    return dict(item,state=state)


def scan(path,start,windows):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in (".mp4",".mov",".mkv",".avi",".m4v"):
        raise ValueError("保存済みのローカル動画を指定してください。")
    if start<0 or not 1 <= windows <= 1800:
        raise ValueError("開始は0以上、区間数は1〜1800です。")
    cap = cv.VideoCapture(str(path))
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not 10<=fps<=240:
            raise ValueError("動画またはフレームレートを確認してください。")
        if start and (not cap.set(cv.CAP_PROP_POS_FRAMES,start)
                      or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-start)>.5):
            raise ValueError("指定位置から再生できません。")
        length = max(7,ceil(.4*fps))
        results = []
        for j in range(windows):
            read = 0

            def block():
                nonlocal read
                for _ in range(length):
                    ok,image = cap.read()
                    if not ok:
                        return
                    read += 1
                    yield cap.get(cv.CAP_PROP_POS_MSEC)/1000,image

            item = inspect_window(block(),fps)
            if item["state"]=="blocked":
                # Advance to the same boundary after an early rejection.
                while read<length and cap.grab():
                    read += 1
            if read!=length:
                break
            results.append(dict(start=start+j*length,**item))
    finally:
        cap.release()
    if not results:
        raise ValueError("区間1つ分の映像を取得できません。")
    counts = Counter(row["state"] for row in results)
    return dict(window_frames=length,requested=windows,complete_windows=len(results),
                counts=dict(counts),rows=results)


if __name__=="__main__":
    p = argparse.ArgumentParser(description="保存録画から静止区間を抽出。入力送信・画像保存なし。")
    p.add_argument("video",type=Path)
    p.add_argument("--start-frame",type=int,default=0)
    p.add_argument("--windows",type=int,default=25)
    p.add_argument("--json",action="store_true")
    opts = p.parse_args()
    cv.setNumThreads(2)
    try:
        result = scan(opts.video,opts.start_frame,opts.windows)
    except (ValueError,OSError,cv.error) as exc:
        p.error(str(exc))
    if opts.json:
        print(json.dumps(result,allow_nan=False,ensure_ascii=False))
    else:
        print("録画の独立区間。試算に使える候補数で、命中数ではありません。")
        print(result["complete_windows"],"/",opts.windows,"区間",result["counts"])
        for row in result["rows"]:
            if row["state"] in ("one","two"):
                print(f"--start-frame {row['start']} --frames {result['window_frames']}",
                      row["state"],row["dx"],row["dy"])
