"""Audit the same target across short interruptions in a local development movie.

The analyst specifies one unoccluded reference frame and a point on the
target. Ground truth is used for scoring only. No commands or frame output.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import hypot
from pathlib import Path

import cv2 as cv
import numpy as np

from click_lock import find, _fit
from cover import Reference
import marker


@dataclass(frozen=True)
class Observation:
    frame: int
    position: tuple | None
    dot: tuple | None
    stripes: tuple
    pts: float


def observe(images, start, first, last, x, y):
    """A loss ends tracking. Keep counting remaining frames in the denominator."""
    pts, frame = next(images)
    initial = [d for d in find(frame) if abs(x-d.x)<=d.w/2 and abs(y-d.y)<=d.h/2]
    if len(initial)!=1 or (b:=_fit(frame,initial[0])) is None:
        raise ValueError("元のバルーンを一意に指定できません。")
    ref = Reference(frame,b)
    position = b.x,b.y
    for i in range(start+1,last+1):
        stamp,frame = next(images)
        if not .009<=stamp-pts<=.026:
            position = None
        pts = stamp
        if position is not None:
            position = ref.locate(frame,*position)
            if position is not None and hypot(position[0]-b.x,position[1]-b.y)>95:
                position = None
        if i>=first:
            yield Observation(i,position,marker.locate(frame),tuple((d.x,d.y) for d in find(frame)),stamp)


def _pairs(items):
    if len(dict(items))!=len(items):
        raise ValueError("重複した画像番号です。")
    return dict(items)


def read_truth(path):
    raw = json.loads(path.read_text(encoding="utf-8-sig"),object_pairs_hook=_pairs)
    if not isinstance(raw,dict):
        raise ValueError("正解はフレーム番号ごとに指定してください。")
    truth = {}
    for key,pos in raw.items():
        if not key.isascii() or not key.isdecimal() or str(int(key))!=key:
            raise ValueError("フレーム番号が不正です。")
        if pos is not None and not (isinstance(pos,list) and len(pos)==2 and
                all(type(c) in (int,float) and 0<=c<n for c,n in zip(pos,(1920,1080)))):
            raise ValueError("座標は1080pの [x,y] または null です。")
        truth[int(key)] = pos
    return truth


def measure(video, windows):
    if (not video.is_file() or video.suffix.lower() not in (".mp4",".mov",".mkv",".m4v",".avi")
            or not 1<=len(windows)<=100):
        raise ValueError("録画か測定区間の指定が不正です。")
    cap = cv.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("録画を開けません。")
        def frames():
            while True:
                ok,image = cap.read()
                if not ok or image.shape!=(1080,1920,3):
                    raise ValueError("録画末尾または解像度変更です。")
                yield cap.get(cv.CAP_PROP_POS_MSEC)/1000,image
        previous = -1
        for start,first,last,x,y,t0,t1 in windows:
            if not (previous<start<first<=last<=start+120 and 0<=x<1920 and 0<=y<1080):
                raise ValueError("重複しない昇順で短い区間を指定してください。")
            if not cap.set(cv.CAP_PROP_POS_FRAMES,start) or not abs(cap.get(cv.CAP_PROP_POS_FRAMES)-start)<=.5:
                raise ValueError("開始位置を確認できません。")
            previous = last
            # Seeking and continuous decoding can assign different frame
            # numbers to the same picture. Check absolute presentation times.
            rows = list(observe(frames(),start,first,last,x,y))
            if not (abs(rows[0].pts*1000-t0)<=1.0 and abs(rows[-1].pts*1000-t1)<=1.0):
                raise ValueError("参照時刻が一致しません。")
            yield from rows
    finally:
        cap.release()


def report(rows,truth):
    counts = Counter()
    errors, dots, gaps = [],[],[]
    if not rows or len(rows)!=len(truth) or set(truth)!={r.frame for r in rows}:
        raise ValueError("画像ごとの目視正解が必要です。")
    for r in rows:
        if r.dot:
            dots.append((r.dot[0]-960,r.dot[1]-540))
        label = truth[r.frame]
        if label is None:
            counts["unknown"]+=1
            continue
        x,y = label
        if any(hypot(a-x,b-y)<=5 for a,b in r.stripes):
            counts["direct"]+=1
        if r.position:
            u,v = r.position
            errors.append(hypot(u-x,v-y))
            if r.dot:
                gaps.append(hypot(u-r.dot[0],v-r.dot[1]))
    total = len(rows)-counts["unknown"]
    lines = [f"全{len(rows)}枚　目視不明{counts['unknown']}枚　照準の点{len(dots)}枚",
             f"目視中心5px以内　縞の候補{counts['direct']}/{total}　"
             f"追跡{sum(e<=5 for e in errors)}/{total}　追跡不明{total-len(errors)}"]
    if errors:
        mid,p95 = np.percentile(errors,[50,95])
        lines.append(f"追跡できた{len(errors)}枚の誤差　中央値{mid:.2f}px　p95 {p95:.2f}px　最大{max(errors):.2f}px")
    if dots:
        x,y = np.median(dots,axis=0)
        lines.append(f"画面中央から見た赤紫の点の中央値　X{x:+.1f} Y{y:+.1f}px")
    if gaps:
        lines.append(f"バルーン推定中心と点の距離　{len(gaps)}枚　中央値{np.median(gaps):.2f}px")
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description="録画の遮蔽区間を採点。着弾や操作結果は判定しません。")
    p.add_argument("video",type=Path)
    p.add_argument("--truth",type=Path,required=True)
    p.add_argument("--window",nargs=7,type=int,action="append",required=True,
                   metavar=("参照","開始","終了","X","Y","開始ms","終了ms"))
    args = p.parse_args(argv)
    cv.setNumThreads(2)
    try:
        truth = read_truth(args.truth)
        rows = list(measure(args.video,args.window))
        print(*report(rows,truth),sep="\n")
    except (OSError,ValueError,OverflowError,cv.error):
        p.error("録画、参照位置、測定区間、対応する正解JSONを確認してください。")


if __name__=="__main__":
    main()
