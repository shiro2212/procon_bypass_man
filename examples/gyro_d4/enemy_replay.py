"""Track YOLO enemies and evaluate D4 forecasts from a local match recording."""
import argparse
from collections import deque
from contextlib import nullcontext
import csv
import json
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np

from camera import displacement
from enemy_io import OnnxEnemy, decoded, movie, timestamps
from enemy_marker import teammate
from enemy_track import HORIZON, Tracker
from enemy_view import render


COLUMNS = ("frame","pts","id","score","x1","y1","x2","y2","x","y","confirmed",
           "target_pts","pred_x","pred_y","caution","rel_vx","rel_vy","gap","source")


def record(i,t,row):
    target = round(t+HORIZON,6) if row.prediction is not None else None
    return (i,t,row.id,row.score,*row.box,*row.center,int(row.confirmed),target,
            *(row.prediction or (None,None)),int(row.caution),*(row.relative or (None,None)),
            row.gap,"d4" if row.gap else "yolo")


def errors(values):
    if not values:
        return None
    return {key:round(float(np.percentile(values,q)),2)
            for key,q in (("median_px",50),("p95_px",95))}


class Report:
    """Score against later measured centers, never passing them to the predictor."""
    def __init__(self):
        self.counts = dict.fromkeys(("frames","duplicates","gaps","tracked_frames",
                                    "peak_simultaneous","confirmed_boxes","relative_velocity",
                                    "forecasts","cautions","image_boxes","image_forecasts",
                                    "measured_frames","measured_boxes","image_runs",
                                    "rejoined","rejoined_boxes"),0)
        self.previous = None
        self.confirmed,self.predicted = set(),set()
        self.pending = deque()
        self.gaps = {}
        self.forecast,self.hold = [],[]

    def observe(self,t,duplicate,rows):
        counts = self.counts
        counts["frames"] += 1
        counts["duplicates"] += int(duplicate)
        if self.previous is not None and not .009<=t-self.previous<=.026:
            counts["gaps"] += 1
        self.previous = t
        active = {r.id:r.center for r in rows if r.confirmed}
        measured = {r.id:r.center for r in rows if r.confirmed and not r.gap}
        counts["measured_frames"] += int(bool(measured))
        counts["measured_boxes"] += len(measured)
        counts["image_boxes"] += len(active)-len(measured)
        self.confirmed.update(active)
        counts["tracked_frames"] += int(bool(active))
        counts["confirmed_boxes"] += len(active)
        counts["peak_simultaneous"] = max(counts["peak_simultaneous"],len(active))
        while self.pending and self.pending[0][0]<=t+.003:
            target,identity,center,prediction = self.pending.popleft()
            # Image-only estimates cannot serve as the later reference.
            if target>=t-.003 and identity in measured:
                self.forecast.append(dist(prediction,measured[identity]))
                self.hold.append(dist(center,measured[identity]))
        for r in rows:
            counts["image_runs"] += int(r.gap==1)
            if not r.gap and r.id in self.gaps:
                counts["rejoined"] += 1
                counts["rejoined_boxes"] += self.gaps[r.id]
            counts["relative_velocity"] += int(r.relative is not None)
            if r.prediction is not None:
                self.pending.append((t+HORIZON,r.id,r.center,r.prediction))
                self.predicted.add(r.id)
                counts["forecasts"] += 1
                counts["image_forecasts"] += int(bool(r.gap))
                counts["cautions"] += int(r.caution)
        self.gaps = {r.id:r.gap for r in rows if r.gap}

    def summary(self):
        return dict(self.counts,confirmed_ids=len(self.confirmed),forecast_ids=len(self.predicted),
                    horizon_ms=round(HORIZON*1000),tolerance_ms=3,
                    same_id_proxy=dict(pairs=len(self.forecast),prediction=errors(self.forecast),
                                       hold=errors(self.hold),
                                       improved=sum(a<b for a,b in zip(self.forecast,self.hold))))


def process(frames,detector,out,*,visual=False,bridge=True):
    """Stream frames in display order, retaining one previous image for local flow."""
    tracker,report = Tracker(),Report()
    previous = None
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    sink = movie(out/"replay.mp4") if visual else nullcontext()
    with (out/"tracks.csv").open("x",newline="",encoding="utf-8") as file, sink as video:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for i,t,image in frames:
            duplicate = (previous is not None
                         and np.array_equal(previous[::64,::64],image[::64,::64])
                         and np.array_equal(previous,image))
            boxes = [] if duplicate else detector(image)
            rows = tracker.update(i,t,boxes,duplicate=duplicate,
                                  frames=(previous,image) if bridge and previous is not None else None,
                                  teammate=lambda box:teammate(image,box),
                                  background=lambda x,y,h:displacement(previous,image,x,y,h))
            report.observe(t,duplicate,rows)
            writer.writerows(record(i,t,r) for r in rows)
            if visual:
                video.write(render(image,rows,pts=t,index=i).tobytes())
            previous = image
    return dict(report.summary(),teammate_vetoes=tracker.vetoed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="new output directory")
    parser.add_argument("--render",action="store_true",help="also create a silent review MP4")
    parser.add_argument("--limit",type=int,help="process only the first N frames")
    parser.add_argument("--no-bridge",action="store_true",help="YOLO-only baseline (D4 v13)")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("出力先には新しいディレクトリ名を指定してください。")
    cv.setNumThreads(2)
    model = OnnxEnemy.load(args.weights)
    pts = timestamps(args.video,args.limit)
    with decoded(args.video,pts,partial=args.limit is not None) as frames:
        result = process(frames,model,args.out,visual=args.render,bridge=not args.no_bridge)
    summary = json.dumps(result,indent=2,allow_nan=False)+"\n"
    (args.out/"summary.json").write_text(summary,encoding="utf-8")
    print(summary,end="")


if __name__=="__main__":
    main()
