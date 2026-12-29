"""Hide three YOLO measurements in a continuous v13 track and score each step.

Only the choice of test windows uses future availability. The bridge receives
past centers followed by its own estimates. The hidden YOLO centers are noisy
references from surviving tracks, not identity labels or ground truth.
"""
import argparse
from collections import defaultdict
import csv
import json
from math import dist, isfinite
from pathlib import Path

from enemy_bridge import Bridge
from enemy_io import decoded, local_file, timestamps
from enemy_marker import teammate
from enemy_replay import errors
from enemy_track import expected


def _center(box):
    x,y,u,v = box
    return (x+u)/2,(y+v)/2


def _baseline(path):
    times,boxes,confirmed = {},{},set()
    with local_file(path,{".csv"}).open(newline="",encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            i,k = int(row["frame"]),int(row["id"])
            t = float(row["pts"])
            box = tuple(float(row[key]) for key in ("x1","y1","x2","y2"))
            x,y,u,v = box
            if (not row["score"] or int(row.get("gap",0)) or (i,k) in boxes
                    or not 0<=x<u<=1920 or not 0<=y<v<=1080
                    or not isfinite(t) or t!=times.setdefault(i,t)):
                raise ValueError("第13版の実測枠だけを含むCSVを指定してください。")
            boxes[i,k] = box
            if int(row["confirmed"]):
                confirmed.add((i,k))
    # Five input rows, then three masked rows and a measured row after the gap.
    # Stride four keeps the masked intervals disjoint for each identity.
    starts,eligible = defaultdict(list),{}
    for i,k in sorted(confirmed):
        if i<eligible.get(k,0):
            continue
        if (all((j,k) in boxes for j in range(i-4,i+1))
                and all((j,k) in confirmed for j in range(i+1,i+5))
                and all(.009<=times[j]-times[j-1]<=.026 for j in range(i-3,i+5))):
            starts[i].append(k)
            eligible[k] = i+4
    return times,boxes,starts


class GapCheck:
    """One pass in display order. Each trial owns an isolated bridge."""

    def __init__(self,csv_path):
        self.times,self.boxes,self.starts = _baseline(csv_path)
        self.unseen = set(self.times)
        self.active = {}
        self.previous = None
        self.index = -1
        self.values = [[],[],[]]

    def observe(self,index,stamp,image):
        if (index!=self.index+1 or not isfinite(stamp)
                or abs(stamp-self.times.get(index,stamp))>.0005):
            raise ValueError("録画と検出CSVのフレーム番号または表示時刻が一致しません。")
        self.index = index
        self.unseen.discard(index)
        continuing = {}
        for k,(bridge,path,box) in self.active.items():
            step = len(path)-5
            guess = bridge.advance(self.previous,image,box,expected(path,stamp))
            if guess is None or teammate(image,guess):
                continue
            center = _center(guess)
            target = _center(self.boxes[index,k])
            self.values[step].append((dist(center,target),dist(path[4][1:],target)))
            if step<2:
                path.append((stamp,*center))
                continuing[k] = bridge,path,guess
        for k in self.starts.get(index,()):
            path = [(self.times[i],*_center(self.boxes[i,k])) for i in range(index-4,index+1)]
            continuing[k] = Bridge(),path,self.boxes[index,k]
        self.active = continuing
        self.previous = image if continuing else None

    def summary(self):
        if self.unseen:
            raise ValueError("検出CSVの末尾まで映像がありません。")
        windows = sum(map(len,self.starts.values()))
        steps = {}
        for step,values in enumerate(self.values,1):
            steps[str(step)] = dict(
                attempted=windows,tracked=len(values),
                bridge=errors([a for a,b in values]),hold=errors([b for a,b in values]),
                improved=sum(a<b for a,b in values),
                within_20px=sum(a<=20 for a,b in values))
        return dict(reference="withheld_yolo_centers",windows=windows,
                    ids=len({k for ids in self.starts.values() for k in ids}),steps=steps)


def evaluate(frames,csv_path):
    check = GapCheck(csv_path)
    for i,t,image in frames:
        check.observe(i,t,image)
    return check.summary()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--tracks",type=Path,required=True,help="v13 tracks.csv")
    parser.add_argument("--out",type=Path,required=True,help="new JSON file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("出力先には新しいファイル名を指定してください。")
    pts = timestamps(args.video)
    with decoded(args.video,pts) as frames:
        report = evaluate(frames,args.tracks)
    with args.out.open("x",encoding="utf-8") as file:
        print(json.dumps(report,indent=2,allow_nan=False),file=file)


if __name__=="__main__":
    main()
