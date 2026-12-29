"""Track YOLO enemies and evaluate D4 forecasts from a local match recording."""
import argparse
from collections import deque
from contextlib import ExitStack
import csv
import filecmp
import json
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np

from camera import displacement
from enemy_device import DeviceFilter
from enemy_io import OnnxEnemy, decoded, local_file, movie, timestamps
from enemy_marker import teammate
from enemy_track import HORIZON, Tracker
from enemy_view import render
from enemy_weak import WeakStarts
from enemy_scale import ScaleCheck
from enemy_crop import CropCheck
from enemy_grid import GridSearch
from enemy_focus import FocusSearch
from enemy_follow import FOLLOW_COLUMNS, GridFollow
from enemy_motion import MOTION_COLUMNS, GridMotion
from enemy_pan import PAN_COLUMNS, PanForecast


COLUMNS = ("frame","pts","id","score","x1","y1","x2","y2","x","y","confirmed",
           "target_pts","pred_x","pred_y","caution","rel_vx","rel_vy","gap","source")


def record(i,t,row):
    target = round(t+HORIZON,6) if row.prediction is not None else None
    source = "d4" if row.gap else "yolo+d4" if row.weak else "yolo"
    if row.scale_checked:
        source = "yolo-pair"
    if row.crop_checked:
        source = "yolo-crop+d4"
    if row.grid_checked:
        source = "grid-d4" if row.gap else "yolo-grid+d4"
    return (i,t,row.id,row.score,*row.box,*row.center,int(row.confirmed),target,
            *(row.prediction or (None,None)),int(row.caution),*(row.relative or (None,None)),
            row.gap,source)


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


def _writer(stack,path,columns):
    file = stack.enter_context(path.open("x",newline="",encoding="utf-8"))
    writer = csv.writer(file)
    writer.writerow(columns)
    return writer


def process(frames,detector,out,*,visual=False,bridge=True,devices=True,compare=False,
            weak=False,compare_weak=False,secondary=None,compare_scale=False,
            cropper=None,compare_crop=False,grid=False,compare_grid=False,
            focus=False,compare_focus=False,follow=False,compare_follow=False,
            motion=False,compare_motion=False,pan=False,compare_pan=False):
    """Keep the original primary results separate from optional cross-checks."""
    tile_modes = ((19,grid,compare_grid),(20,focus,compare_focus),(21,follow,compare_follow),
                  (22,motion,compare_motion),(23,pan,compare_pan))
    requested = [version for version,single,pair in tile_modes for flag in (single,pair) if flag]
    if requested and (cropper is None or compare_crop or len(requested)>1):
        raise ValueError(f"第{max(requested)}版には部分拡大モデルと単一のモード指定が必要です。")
    if compare_crop and cropper is None:
        raise ValueError("第18版の比較には部分拡大用モデルが必要です。")
    if cropper is not None and (secondary is None or compare_scale
                                or cropper is detector or cropper is secondary):
        raise ValueError("第18版には主・補助・部分拡大用の3つのモデルが必要です。")
    if secondary is not None and secondary is detector:
        raise ValueError("同じ検出器だけで2回照合することはできません。")
    if compare_scale and secondary is None:
        raise ValueError("第17版との比較には補助モデルが必要です。")
    if secondary is not None and (weak or compare_weak or compare or not bridge or not devices):
        raise ValueError("第17版の補助モデルは他の比較や旧版指定と併用できません。")
    if (weak or compare_weak) and (compare or not bridge or not devices or (weak and compare_weak)):
        raise ValueError("第16版の指定は旧版や他の比較モードと併用できません。")
    if compare and not (bridge and devices):
        raise ValueError("3版比較と単独の旧版指定は同時に使えません。")
    selected = "v13" if not bridge else "v15" if devices else "v14"
    versions = ("v13","v14","v15") if compare else (selected,)
    if weak or compare_weak:
        selected = "v16"
        versions = ("v15","v16") if compare_weak else ("v16",)
    scale = ScaleCheck() if secondary is not None else None
    if scale:
        selected = "v17"
        versions = ("v16","v17") if compare_scale else ("v17",)
    crop = CropCheck() if cropper is not None else None
    if crop:
        selected = "v18"
        versions = ("v17","v18") if compare_crop else ("v18",)
    searches = {}
    if grid or compare_grid or compare_focus:
        searches["v19"] = GridSearch()
        selected = "v19"
        versions = ("v18","v19") if compare_grid else ("v19",)
    normal = PanForecast() if pan or compare_pan else None
    predictor = GridMotion() if motion or compare_motion or normal is not None else None
    follower = GridFollow() if follow or compare_follow or predictor is not None else None
    if focus or compare_focus or follower is not None:
        searches["v20"] = FocusSearch()
        selected = "v20"
        versions = ("v19","v20") if compare_focus else ("v20",)
    if follower is not None:
        selected = "v21"
        versions = ("v20","v21") if compare_follow else ("v21",)
    if predictor is not None:
        selected = "v22"
        versions = ("v21","v22") if compare_motion else ("v22",)
    if normal is not None:
        selected = "v23"
        versions = ("v22","v23") if compare_pan else ("v23",)
    multiple = len(versions)>1
    reports = {key:Report() for key in versions}
    extra = WeakStarts() if weak or compare_weak or scale else None
    rescued = promoted = 0
    tracker = Tracker()
    baseline = Tracker() if "v13" in versions else None
    screen = DeviceFilter() if selected not in ("v13","v14") else None
    blocked_ids = set()
    blocked_boxes = blocked_forecasts = 0
    previous = None
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    with ExitStack() as stack:
        writers = {}
        for key in versions:
            filename = key+"-tracks.csv" if multiple else "tracks.csv"
            writers[key] = _writer(stack,out/filename,COLUMNS)
        if screen:
            audit = _writer(stack,out/"device-vetoes.csv",
                            ("frame","pts","id","source","confirmed","had_forecast"))
        if extra:
            recovery = _writer(stack,out/"weak-starts.csv",
                ("frame","pts","id","mode","score","window","min_score","min_image_iou"))
        if scale:
            checks = _writer(stack,out/"scale-checks.csv",
                ("frame","pts","id","primary","secondary","iou","past_hits","selected"))
        if crop:
            crops = _writer(stack,out/"crop-checks.csv",
                ("frame","pts","id","left","top","width","height","seed_age","support_frames",
                 "seed_score","crop_score","seed_iou","correlation","previous_iou",
                 "motion_px","upper_body"))
        scans = {}
        for key in searches:
            name = "grid-checks.csv" if key=="v19" else "focus-checks.csv"
            scans[key] = _writer(stack,out/name,
                ("frame","pts","id","left","top","width","height","revisit_age",
                 "score","previous_score","previous_iou","correlation","older_correlation",
                 "motion_px"))
        if follower is not None:
            links = _writer(stack,out/"follow-checks.csv",("frame","pts",*FOLLOW_COLUMNS))
        if predictor is not None:
            motions = _writer(stack,out/"motion-checks.csv",("frame","pts",*MOTION_COLUMNS))
        if normal is not None:
            pans = _writer(stack,out/"pan-checks.csv",("frame","pts",*PAN_COLUMNS))
        video = stack.enter_context(movie(out/"replay.mp4")) if visual else None
        for i,t,image in frames:
            duplicate = (previous is not None
                         and np.array_equal(previous[::64,::64],image[::64,::64])
                         and np.array_equal(previous,image))
            boxes = [] if duplicate else list(detector(image))
            args = dict(duplicate=duplicate,teammate=lambda box:teammate(image,box),
                        background=lambda x,y,h:displacement(previous,image,x,y,h))
            current = {}
            if baseline is not None:
                current["v13"] = baseline.update(i,t,boxes,**args)
            if bridge:
                pair = (previous,image) if previous is not None else None
                current["v14"] = tracker.update(i,t,boxes,frames=pair,**args)
            if screen:
                current["v15"],rejected = screen.update(image,current["v14"])
                for row in rejected:
                    blocked_ids.add(row.id)
                    blocked_boxes += int(row.confirmed)
                    blocked_forecasts += int(row.prediction is not None)
                    audit.writerow((i,t,row.id,"d4" if row.gap else "yolo",
                                    int(row.confirmed),int(row.prediction is not None)))
            if extra:
                current["v16"],added = extra.update(i,t,previous,image,boxes,
                    current["v15"],rejected,duplicate=duplicate)
                for row,path in added:
                    rescued += 1
                    promoted += int(row.id>0)
                    recovery.writerow((i,t,row.id,"early" if row.id>0 else "new",
                        row.score,len(path.samples),min(d.score for d in path.samples),
                        min(path.overlaps)))
            if scale:
                current["v17"],added = scale.update(i,t,image,boxes,current["v16"],
                                                    rejected,secondary,duplicate=duplicate)
                for entry in added:
                    checks.writerow((i,t,*entry))
            if crop:
                current["v18"],added = crop.update(i,t,previous,image,boxes,current["v17"],
                                                   rejected,cropper,duplicate=duplicate)
                for entry in added:
                    crops.writerow((i,t,*entry))
            # Both search policies start from the same v18 results.
            for key,search in searches.items():
                current[key],added = search.update(i,t,previous,image,boxes,current["v18"],
                                                   rejected,cropper,duplicate=duplicate)
                for entry in added:
                    scans[key].writerow((i,t,*entry))
            if follower is not None:
                # Keep the v20 measurement IDs unchanged for comparison and auditing.
                current["v21"],added = follower.update(i,t,previous,image,current["v20"],
                                                       rejected,duplicate=duplicate)
                for entry in added:
                    links.writerow((i,t,*entry))
            if predictor is not None:
                # Run both forecasts on the exact same tracks and optical history.
                current["v22"],added = predictor.update(i,t,previous,image,current["v21"],
                                                        follower,duplicate=duplicate)
                for entry in added:
                    motions.writerow((i,t,*entry))
            if normal is not None:
                current["v23"],added = normal.update(i,t,previous,image,current["v22"],
                                                     duplicate=duplicate)
                for entry in added:
                    pans.writerow((i,t,*entry))
            for key,report in reports.items():
                report.observe(t,duplicate,current[key])
                writers[key].writerows(record(i,t,r) for r in current[key])
            if visual:
                video.write(render(image,current[selected],pts=t,index=i).tobytes())
            previous = image
    results = {key:dict(report.summary(),teammate_vetoes=(
                   baseline if key=="v13" else tracker).vetoed)
               for key,report in reports.items()}
    for version,stats in results.items():
        if version not in ("v13","v14"):
            stats["device_vetoes"] = dict(ids=len(blocked_ids),
                confirmed_boxes=blocked_boxes,forecasts=blocked_forecasts)
        if extra and version!="v15":
            stats["weak_starts"] = dict(confirmed_boxes=rescued,
                early_boxes=promoted,new_boxes=rescued-promoted)
        if scale and version!="v16":
            stats["scale_checks"] = scale.summary()
        if crop and version!="v17":
            stats["crop_checks"] = crop.summary()
    for key,search in searches.items():
        name = "grid_checks" if key=="v19" else "focus_checks"
        summary = search.summary()
        if key in results:
            results[key][name] = summary
        if key=="v20" and follower is not None:
            follow_stats = follower.summary()
            for version in ("v21","v22","v23"):
                if version in results:
                    results[version][name] = summary.copy()
                    results[version]["follow_checks"] = follow_stats.copy()
    if predictor is not None:
        motion_stats = predictor.summary()
        for version in ("v22","v23"):
            if version in results:
                results[version]["motion_checks"] = motion_stats.copy()
    if normal is not None:
        results["v23"]["pan_checks"] = normal.summary()
    return results if multiple else results[selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="new output directory")
    parser.add_argument("--render",action="store_true",help="also create a silent review MP4")
    parser.add_argument("--limit",type=int,help="process only the first N frames")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-bridge",action="store_true",help="YOLO-only baseline (D4 v13)")
    mode.add_argument("--no-device-filter",action="store_true",help="D4 v14 including image bridge")
    mode.add_argument("--compare",action="store_true",help="compare v13, v14 and v15 in one pass")
    mode.add_argument("--weak-start",action="store_true",help="D4 v16 image-verified weak starts")
    mode.add_argument("--compare-weak",action="store_true",help="compare v15 and v16 in one pass")
    mode.add_argument("--second-weights",type=Path,help="second ONNX for v17 only")
    mode.add_argument("--compare-scale",type=Path,metavar="SECOND_ONNX",
                      help="compare v16 and v17 using an additional ONNX model")
    mode.add_argument("--crop-weights",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="v18 only, with the v17 secondary and a 320 crop model")
    mode.add_argument("--compare-crop",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="compare v17 and v18 with the same secondary model")
    mode.add_argument("--grid-weights",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="v19 only, with candidate-independent search across the play area")
    mode.add_argument("--compare-grid",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="compare v18 and v19 with the same three models")
    mode.add_argument("--focus-weights",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="v20 only, with adaptive tile search")
    mode.add_argument("--compare-focus",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="compare v19 and v20 with the same three models")
    mode.add_argument("--follow-weights",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="v21 only, tracking adaptive tile detections across frames")
    mode.add_argument("--compare-follow",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="compare v20 and v21 with the same adaptive tile measurements")
    mode.add_argument("--motion-weights",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="v22 only, refining 100 ms forecasts on adaptive tile tracks")
    mode.add_argument("--compare-motion",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="compare v21 and v22 forecasts on the same adaptive tile tracks")
    mode.add_argument("--pan-weights",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="v23 only, refining ordinary 100 ms forecasts using camera motion")
    mode.add_argument("--compare-pan",type=Path,nargs=2,metavar=("SECOND_ONNX","CROP_ONNX"),
                      help="compare v22 and v23 forecasts on the same tracks")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("出力先には新しいディレクトリ名を指定してください。")
    cv.setNumThreads(2)
    pair = (args.crop_weights or args.compare_crop or args.grid_weights or args.compare_grid
            or args.focus_weights or args.compare_focus or args.follow_weights or args.compare_follow
            or args.motion_weights or args.compare_motion or args.pan_weights or args.compare_pan)
    second = pair[0] if pair else args.second_weights or args.compare_scale
    if second and filecmp.cmp(local_file(args.weights,{".onnx"}),
                               local_file(second,{".onnx"}),shallow=False):
        parser.error("主モデルと補助モデルには異なるONNXを書き出してください。")
    model = OnnxEnemy.load(args.weights,proposals=second is not None)
    secondary = OnnxEnemy.load(second,secondary=True) if second is not None else None
    cropper = None
    if pair:
        cropper = OnnxEnemy.load(pair[1],secondary=True)
        if cropper.side!=320 or secondary.side==320:
            parser.error("部分拡大専用に320入力のONNXを指定してください。")
    pts = timestamps(args.video,args.limit)
    with decoded(args.video,pts,partial=args.limit is not None) as frames:
        result = process(frames,model,args.out,visual=args.render,bridge=not args.no_bridge,
                         devices=not args.no_device_filter,compare=args.compare,
                         weak=args.weak_start,compare_weak=args.compare_weak,
                         secondary=secondary,compare_scale=args.compare_scale is not None,
                         cropper=cropper,compare_crop=args.compare_crop is not None,
                         grid=args.grid_weights is not None,compare_grid=args.compare_grid is not None,
                         focus=args.focus_weights is not None,compare_focus=args.compare_focus is not None,
                         follow=args.follow_weights is not None,compare_follow=args.compare_follow is not None,
                         motion=args.motion_weights is not None,compare_motion=args.compare_motion is not None,
                         pan=args.pan_weights is not None,compare_pan=args.compare_pan is not None)
    summary = json.dumps(result,indent=2,allow_nan=False)+"\n"
    (args.out/"summary.json").write_text(summary,encoding="utf-8")
    print(summary,end="")


if __name__=="__main__":
    main()
