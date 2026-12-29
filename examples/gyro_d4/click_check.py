"""Compare exact and outline-assisted clicks on one bounded recording."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from math import dist
from pathlib import Path

import cv2 as cv

from follow import recording
from preview_track import Click, Frame, Preview
from preview_view import TOP, _point, mouse_to_frame
from replay_score import labels


@dataclass
class Score:
    trials: int = 0
    started: int = 0
    finished: int = 0
    known: int = 0
    tracked: int = 0
    close: int = 0
    compared: int = 0
    wrong: int = 0
    unknown: int = 0
    hidden: int = 0
    compared_outputs: int = 0

    def add(self,first,centers,truth,other):
        self.trials += 1
        self.started += centers[0] is not None
        self.finished += centers[12] is not None
        for step in (3,6,9,12):
            pos = centers[step]
            target = truth[first+step]
            if target is None:
                self.unknown += 1
                self.hidden += pos is not None
                continue
            self.known += 1
            self.tracked += pos is not None
            self.close += pos is not None and dist(pos,target)<=5
            rival = other.get(first+step)
            if rival is not None and dist(rival,target)>10:
                self.compared += 1
                self.compared_outputs += pos is not None
                self.wrong += pos is not None and dist(pos,rival)<dist(pos,target)

    def __str__(self):
        return (f"開始 {self.started}/{self.trials}回　12F完走 {self.finished}/{self.trials}回　"
                f"追跡 {self.tracked}/{self.known}点　5px以内 {self.close}/{self.known}点\n"
                f"別個体との比較　追跡 {self.compared_outputs}/{self.compared}点　"
                f"別個体に近い出力 {self.wrong}点　"
                f"中心不明時の出力 {self.hidden}/{self.unknown}点")


def _track(frames,point,snap,pool):
    centers = [None]*13
    if point is None:  # Displaced outside the video. Count a failed click.
        return centers
    preview = Preview(match_pool=pool)
    try:
        click = Click(frames[0].index,point,snap)
        for i,frame in enumerate(frames):
            centers[i] = preview.feed(frame,click if i==0 else None).center
            if centers[i] is None:
                break
    finally:
        preview.clear()
    return centers


def sweep(images,first,truth,other=None,offset=4):
    """Return (exact, assisted) scores. Offset is in 1280 x 720 display pixels."""
    if type(offset) is not int or not 0<=offset<=20:
        raise ValueError("表示上のずれは0〜20pxの整数で指定してください。")
    shifts = [(offset,0),(-offset,0),(0,offset),(0,-offset)] if offset else [(0,0)]
    scores = Score(),Score()
    frames = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(pts,image) in enumerate(images,first):
            frames.append(Frame(i,pts,image))
            if len(frames)<13:
                continue
            start = frames[0].index
            if truth[start] is not None:
                x,y = _point(truth[start])
                for dx,dy in shifts:
                    point = mouse_to_frame(x+dx,TOP+y+dy)
                    for snap,score in zip((False,True),scores):
                        centers = _track(frames,point,snap,pool)
                        score.add(start,centers,truth,other or {})
            frames = frames[-1:]
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description="録画でクリックずれと中心補正を比較",allow_abbrev=False)
    parser.add_argument("video",type=Path)
    parser.add_argument("--window",type=int,nargs=5,required=True,
                        metavar=("SEEK","FIRST","LAST","T0_MS","T1_MS"))
    parser.add_argument("--truth",type=Path,required=True)
    parser.add_argument("--other",type=Path)
    parser.add_argument("--offset",type=int,default=4,help="1280×720表示の上下左右のずれ（0〜20px）")
    args = parser.parse_args(argv)
    first,last = args.window[1:3]
    cv.setNumThreads(2)
    try:
        truth = labels(args.truth,first,last)
        other = labels(args.other,first,last) if args.other else None
        with closing(recording(args.video,*args.window)) as images:
            exact,snap = sweep(images,first,truth,other,args.offset)
    except (OSError,cv.error):
        parser.error("録画と目視位置のファイルを確認してください。")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"表示上のずれ {args.offset}px　開始不可・途中停止を分母に含む")
    print("通常",exact)
    print("中心補正",snap)


if __name__=="__main__":
    main()
