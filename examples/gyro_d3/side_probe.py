"""Experimental side-view hypotheses. Only compare on annotated stills.

Kept out of observe.py until it has been evaluated independently. This
module never reads video, opens a window or issues a control instruction.
"""
import argparse
from math import hypot
from pathlib import Path
import zipfile

import cv2 as cv
import numpy as np

from balloon import detect
from evaluate import FrameScore, frames, match, read_labels, report
from selection import Detection

_COLOR = np.array([[-1,1.65,-.65]],np.float32)
_JOIN = np.ones((7,3),np.uint8)


def side_candidates(a, front):
    """Provisional extra boxes in 1080p coordinates. No confidence calibration."""
    if a.shape != (1080,1920,3) or a.dtype != np.uint8:
        raise ValueError("1920×1080のBGRカラー画像が必要です。")
    small = cv.resize(a,(960,540),interpolation=cv.INTER_LINEAR)
    mask = cv.inRange(cv.transform(small,_COLOR),29,255)
    hsv = cv.cvtColor(small,cv.COLOR_BGR2HSV)
    mask = cv.bitwise_and(mask,cv.inRange(hsv,(15,80,50),(38,255,255)))
    closed = cv.morphologyEx(mask,cv.MORPH_CLOSE,_JOIN)
    for c in cv.findContours(closed,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        left,top,w,h = cv.boundingRect(c)
        x,y = 2*left+w,2*top+h
        if not (29 <= h <= 157 and .36 <= w/h <= .74 and cv.contourArea(c) > .46*w*h
                and 192 <= x <= 1728 and 108 <= y <= 972):
            continue
        if any(hypot(x-b.x,y-b.y) < .4*max(b.h,2*h) for b in front):
            continue
        r = round(1.3*h)
        if r > min(x,1920-x,y,1080-y):
            continue
        patch = cv.resize(a[y-r:y+r,x-r:x+r],(100,100))
        hsv = cv.cvtColor(patch,cv.COLOR_BGR2HSV)
        m = cv.inRange(hsv,(14,66,43),(39,255,255))
        m &= cv.inRange(cv.transform(patch,_COLOR),14,255)
        m = cv.morphologyEx(m,cv.MORPH_CLOSE,_JOIN)
        core = m[23:70,42:58].mean()/255
        crown = m[16:33,46:54].mean()/255
        bottom = m[62:80,38:62].mean()/255
        outside = (m[18:69,:21].mean()+m[18:69,79:].mean())/510
        top_corners = (m[10:24,24:38].mean()+m[10:24,62:76].mean())/510
        highlight = hsv[12:40,38:62,2].max()
        if (core < .77 or crown < .75 or bottom < .50 or outside > .25
                or top_corners > .19 or highlight < 156):
            continue
        # A vertical seam or highlight must be visible near the crown.
        intensity = patch[20:47,37:64,1]
        vertical = np.abs(cv.Sobel(intensity,cv.CV_32F,1,0))
        if np.max(vertical.mean(axis=0)) < 68:
            continue
        center_y = y+.05*h
        if 108 <= center_y <= 972:
            yield Detection(x,round(center_y,2),round(1.14*h,2),round(2.10*h,2),.83)


def compare(source, label_path):
    labels = read_labels(label_path)
    before,after = [],[]
    for i, frame in frames(source, labels):
        if frame.shape[:2] != (1080,1920):
            frame = cv.resize(frame,(1920,1080))
        front = [b for b in detect(frame) if b.score >= .70]
        extra = list(side_candidates(frame,front))
        for out,boxes in ((before,front),(after,front+extra)):
            errors = match(labels[i],[(b.x,b.y,b.h) for b in boxes])
            out.append(FrameScore(i,errors,len(boxes)-len(errors),len(labels[i])-len(errors)))
    return before,after


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="横向き候補の追加前後を同じ正解で比較。録画再生への採用は未定。")
    p.add_argument("source",type=Path)
    p.add_argument("--labels",required=True,type=Path)
    args = p.parse_args()
    try:
        before,after = compare(args.source,args.labels)
    except (OSError,ValueError,RuntimeError,EOFError,zipfile.BadZipFile,cv.error):
        p.error("比較できません。画像と正解を確認してください。")
    print("基本検出",report(before),"横向き候補を追加した仮評価",report(after),sep="\n")
