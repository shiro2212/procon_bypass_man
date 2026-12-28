"""Read-only D3 replay. Local video files only. No controller, SSH or camera."""
import argparse
from collections import Counter
from dataclasses import asdict
from math import hypot, isfinite
from pathlib import Path
import json
import sys
import time

import cv2 as cv
import numpy as np

from balloon import detect
from selection import Selection, Selector

# The only D2 import is a pure, bounded coordinate model.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"gyro_d2"))
from point_model import plan


def offset(target, width, height):
    """Return only image coordinates and eligibility, never a device command."""
    if target is None:
        return None
    x = round(target.x*1920/width-960)
    y = round(target.y*1080/height-540)
    if hypot(x,y) <= 5:
        status = "center"
    else:
        try:
            plan(x,y)
            status = "in_range"
        except ValueError:
            status = "outside"
    return dict(dx=x,dy=y,d2=status)


class Observer:
    def __init__(self,width,height,fps,*,refine=False):
        self.refine = refine
        self.selector = Selector(width,height,fps=fps)
        self.width,self.height = width,height
        self.sample = None
        self.repeats = 0
        self.frozen = False

    def step(self, frame, pts):
        if frame.shape != (self.height,self.width,3):
            raise ValueError("映像の解像度または形式が変化しました。")
        sample = frame[::9,::11]
        self.repeats = self.repeats+1 if np.array_equal(self.sample,sample) else 0
        self.sample = sample.copy()
        self.frozen |= self.repeats >= 2
        boxes = detect(frame,refine=self.refine)
        if self.frozen:
            return boxes, Selection("blocked",None,"repeated_frames",0), None
        selection = self.selector.update(pts,boxes)
        return boxes,selection,offset(selection.target,self.width,self.height)


def overlay(frame, boxes, sel, point):
    image = cv.resize(frame,(960,540),interpolation=cv.INTER_AREA)
    s = 540/frame.shape[0]
    for d in boxes:
        x,y,w,h = round(d.x*s),round(d.y*s),round(d.w*s/2),round(d.h*s/2)
        color = (238,206,72) if d.score >= .7 else (115,115,115)
        cv.rectangle(image,(x-w,y-h),(x+w,y+h),color,1,cv.LINE_AA)
        cv.circle(image,(x,y),2,color,-1,cv.LINE_AA)
    cv.drawMarker(image,(480,270),(255,255,255),cv.MARKER_CROSS,21,2)
    text = f"D3  /  OFFLINE    {sel.state.upper()}   {sel.reason}"
    if sel.target:
        dest = round(sel.target.x*s),round(sel.target.y*s)
        cv.circle(image,dest,11,(97,255,160),2,cv.LINE_AA)
        text += f"    ({point['dx']:+},{point['dy']:+}) px   {point['d2']}"
    cv.rectangle(image,(0,0),(960,36),(27,23,22),-1)
    cv.putText(image,text,(16,25),cv.FONT_HERSHEY_SIMPLEX,.61,(242,242,242),1,cv.LINE_AA)
    return image


def analyze(path, start, count, *, trace=None, preview=False):
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in (".mp4",".mov",".mkv",".avi",".m4v"):
        raise ValueError("ローカルの動画ファイルを指定してください。")
    if start < 0 or not 1 <= count <= 36000:
        raise ValueError("開始フレームは0以上、枚数は1〜36000で指定してください。")
    cap = cv.VideoCapture(str(path))
    observer = output = None
    elapsed, states = [], Counter()
    initial, last, locked_at, first_point = None, None, None, None
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not isfinite(fps) or not 10 <= fps <= 240:
            raise ValueError("動画のフレームレートを確認してください。")
        if start and (not cap.set(cv.CAP_PROP_POS_FRAMES,start)
                      or abs(cap.get(cv.CAP_PROP_POS_FRAMES)-start) > .5):
            raise ValueError("指定フレームに移動できません。")
        if trace is not None:
            output = Path(trace).open("x",encoding="utf8")
        for index in range(start,start+count):
            ok,frame = cap.read()
            if not ok:
                break
            pts = cap.get(cv.CAP_PROP_POS_MSEC)/1000
            if not isfinite(pts) or pts < 0:
                raise ValueError("映像時刻を取得できません。")
            if observer is None:
                observer = Observer(frame.shape[1],frame.shape[0],fps)
                initial = pts
            begin = time.perf_counter()
            boxes,sel,point = observer.step(frame,pts)
            elapsed.append((time.perf_counter()-begin)*1000)
            states[sel.state] += 1
            if point and locked_at is None:
                locked_at, first_point = (pts-initial)*1000, point
            state = (sel.state,sel.reason)
            if state != last:
                print(f"#{index}  {sel.state}  {sel.reason}", point or "")
            last = state
            if output:
                row = dict(index=index, pts=pts, boxes=list(map(asdict,boxes)),
                           selection=asdict(sel), offset=point, ms=elapsed[-1])
                output.write(json.dumps(row,allow_nan=False)+"\n")
            if preview:
                cv.imshow("D3 offline",overlay(frame,boxes,sel,point))
                if cv.waitKey(max(1,round(1000/fps-elapsed[-1]))) & 255 in (27,ord("q")):
                    break
    finally:
        cap.release()
        if output:
            output.close()
        if preview:
            cv.destroyAllWindows()
    if not elapsed:
        raise ValueError("指定位置から映像を取得できません。")
    return dict(frames=len(elapsed),requested=count,counts=dict(states),
                first_ms=locked_at,first_point=first_point,
                median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)))


def main(argv=None):
    p = argparse.ArgumentParser(description="D3 保存動画のみ。試し撃ち場の黄バルーンを確認します。操作出力なし。")
    p.add_argument("video",type=Path)
    p.add_argument("--start-frame",type=int,default=0)
    p.add_argument("--frames",type=int,default=120)
    p.add_argument("--preview",action="store_true")
    p.add_argument("--trace",type=Path,help="数値記録を新規ファイルに保存")
    a = p.parse_args(argv)
    cv.setNumThreads(2)
    try:
        info = analyze(a.video,a.start_frame,a.frames,trace=a.trace,preview=a.preview)
    except (OSError,ValueError,cv.error) as exc:
        p.error(str(exc))
    print("検出と選択の処理時間。動画読込・表示時間を除外。操作出力なし。")
    print(json.dumps(info,ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
