"""Score the causal cursor at fixed anchors and short, independently estimated reference spans."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from math import dist
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from enemy_aim_reference import build
from enemy_aim_replay import STEP, windows
from enemy_aim_track import CENTER, LATENCY, Target, cursor
from enemy_purple_overlap import STAGES
from enemy_track import Detection
from enemy_training_audit import checked
from enemy_validation import read, require, unique, write


TRUTH = ("d122dadb6a44cee4dfb96fd7191a0c0e3afc316db17a93290910eb1dd359590c",
         "764d1e3347ffea68b0a47645ebdeac7795aad284eeacae4bf7832143250d2e9b")
MODES = ("fixed", "delayed", "lead", "short", "instant")
KEYS = ("x1", "y1", "x2", "y2")


def truth_rows(v24, v34):
    result = []
    for path, digest in zip((v24/"truth.csv", v34/"extension/truth.csv"), TRUTH):
        checked(path, digest)
        result.extend(read(path))
    return result


class Frames:
    def __init__(self, work, window, start, end):
        self.path = work / window[0]
        self.times = {int(r["frame"]): (int(r["n"]), float(r["pts"]))
                      for r in read(self.path/"times.csv") if r["window"] == window}
        require(list(self.times) == list(range(start-STEP, end+1)), "Missing frame index")
        pts = [t for n, t in self.times.values()]
        require(min(np.diff(pts)) > 0, "Nonmonotone timestamps")

    def picture(self, frame):
        return self.path / f"{self.times[frame][0]:04d}.jpg"

    @lru_cache(maxsize=36)
    def __getitem__(self, frame):
        im = cv.imread(str(self.picture(frame)), cv.IMREAD_GRAYSCALE)
        require(im is not None and im.shape == (540, 960), "Missing archive image")
        return im


def follow(frames, start, end, measurements, *, tracker=None):
    """No reference labels available to the selector or simulated actuator."""
    require(sorted(measurements) == list(range(start-STEP, end, STEP)), "Incomplete detector output")
    target, tracks = Target() if tracker is None else tracker, []
    for i in range(start-STEP, end):
        pts = frames.times[i][1]
        boxes = [Detection(tuple(d[:4]), d[4]) for d in measurements.get(i, [])]
        image = frames[i] if boxes or target.item is not None else None
        identity, item, event, forecast = target.update(image, pts, boxes)
        tracks.append(dict(frame=i, pts=pts, dt=frames.times[i+1][1]-pts,
                           id=identity, event=event, count=len(boxes),
                           box=item.box if item else None, center=item.center if item else None,
                           score=item.score if item else None, forecast=forecast))
        if tracker is not None:
            tracks[-1].update(audit=target.audit, method="idle" if item is None else
                              "measure" if item.score is not None else target.audit.get("method", "fixed"))
    positions = dict(delayed=cursor(tracks, LATENCY), lead=cursor(tracks, LATENCY, predict=True),
                     short=cursor(tracks, .1), instant=cursor(tracks, 0))
    for row in tracks:
        row["fixed"] = CENTER
        for mode, points in positions.items():
            point, aim_id = next(points)
            row[mode] = point
            if mode == "delayed":
                row["aim_id"] = aim_id
    return tracks


def inside(center, box):
    x, y, u, v = box
    return x <= center[0] < u and y <= center[1] < v


def nearest_ref(refs):
    def key(ref):
        x, y, u, v = ref["box"]
        return dist(CENTER, ((x+u)/2, (y+v)/2)), ref["ref"]
    return min(refs, key=key)


def frame_scores(rows):
    for row in rows:
        refs = row["refs"]
        if refs:
            closest = nearest_ref(refs)
            for mode in MODES:
                point = row[mode]
                row[mode+"_hit"] = any(inside(point, r["box"]) for r in refs)
                row[mode+"_nearest"] = inside(point, closest["box"])
        row["same_id_hit"] = (row["box"] is not None and row["id"] == row["aim_id"]
                              and inside(row["delayed"], row["box"]))


def aggregate(label, rows):
    anchors = [r for r in rows if any(x["offset"] == 0 for x in r["refs"])]
    seconds = lambda seq: sum(r["dt"] for r in seq)
    scored = [r for r in rows if r["refs"]]
    tracks = [r for r in rows if r["id"] is not None]
    stats = dict(group=label, frames=len(rows), seconds=seconds(rows), selected_s=seconds(tracks),
                 selected_frames=len(tracks), hit_selected_s=seconds(r for r in tracks if r["same_id_hit"]),
                 switches=sum(r["event"] == "switch" for r in rows),
                 fresh=sum(r["event"] in ("acquire", "reacquire") for r in rows),
                 competition=sum(r["count"] > 1 for r in rows), anchors=len(anchors),
                 scored_frames=len(scored), scored_s=seconds(scored),
                 selected_scored_s=seconds(r for r in scored if r["box"] is not None),
                 other_ref_s=seconds(r for r in scored if r["delayed_hit"] and not r["delayed_nearest"]))
    for mode in MODES:
        for kind in ("hit", "nearest"):
            field = mode+"_"+kind
            total = seconds(r for r in scored if r[field])
            stats[field+"_s"] = total
            stats[field+"_pct"] = 100*total/stats["scored_s"] if scored else None
            stats[field+"_anchors"] = sum(r[field] for r in anchors)
    return stats


def compare(window, frames, start, end, det, truth):
    measurements = unique(read(det/(window+".csv")), lambda r: int(r["frame"]))
    require(all(r["window"] == window for r in measurements.values()), "Wrong detector stream")
    rows = follow(frames, start, end, {i: json.loads(r["boxes"]) for i, r in measurements.items()})
    estimates = build(window, frames, [r for r in truth if r["window"] == window])
    by_frame = defaultdict(list)
    for r in estimates:
        by_frame[r["frame"]].append(dict(ref=r["ref"], box=[r[k] for k in KEYS], offset=r["offset"]))
    for r in rows:
        r.update(window=window, refs=by_frame[r["frame"]])
    frame_scores(rows)
    return rows, estimates


def save_window(work, window, bounds, truth, root):
    start, end = bounds
    frames = Frames(work, window, start, end)
    rows, estimates = compare(window, frames, start, end, root/"detections", truth)
    require(all(start <= r["frame"] < end for r in estimates), "Reference beyond window")
    folder = root/"records"
    folder.mkdir(exist_ok=True)
    data = json.dumps(dict(rows=rows, estimates=estimates), allow_nan=False, separators=(",", ":"))
    with (folder/(window+".json")).open("x", encoding="utf-8") as f:
        f.write(data)
    print(window, aggregate(window, rows[STEP:])["selected_frames"], len(estimates), flush=True)


def movie(folder, frames, window, start):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-framerate", "60",
               "-start_number", str(frames.times[start][0]), "-i", str(frames.path/"%04d.jpg"),
               "-frames:v", "900", "-an", "-c:v", "libx264", "-threads", "3",
               "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(folder/(window+".mp4"))]
    subprocess.run(command, check=True)


def render(root, clips):
    template = Path(__file__).with_name("enemy_aim.html").read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "Unexpected template")
    data = json.dumps(dict(clips=clips), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (root/"review.html").write_text(template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8")


def finalize(plan, root):
    all_rows, estimates, clips, per_window = [], [], [], []
    for window, (start, end) in plan.items():
        log = json.loads((root/"records"/(window+".json")).read_text())
        rows = log["rows"][STEP:]
        require([r["frame"] for r in rows] == list(range(start, end)), "Wrong frames")
        all_rows.extend(rows)
        estimates.extend(log["estimates"])
        per_window.append(aggregate(window, rows))
        frames = [dict(frame=r["frame"], pts=r["pts"], x=r["delayed"][0], y=r["delayed"][1],
                       id=r["id"], box=r["box"], refs=r["refs"], event=r["event"]) for r in rows]
        clips.append(dict(window=window, stage=STAGES[window[0]], src=f"clips/{window}.mp4", frames=frames))
    require(len(all_rows) == 25200 and sum(r["offset"] == 0 for r in estimates) == 80, "Incomplete score")
    totals = [aggregate("all", all_rows)] + [aggregate(k, [r for r in all_rows if r["window"][0] == k])
                                             for k in sorted(STAGES)]
    require(totals[0]["anchors"] == 69, "Missing reference instant")
    write(root/"summary.csv", totals)
    write(root/"windows.csv", per_window)
    write(root/"references.csv", estimates)
    render(root, clips)


def run(v24, v34, work, root, decisions=None):
    cv.setNumThreads(1)
    plan = windows(v24, v34)
    truth = truth_rows(v24, v34)
    (root/"clips").mkdir()
    for w, (start, end) in plan.items():
        save_window(work, w, (start, end), truth, root)
        movie(root/"clips", Frames(work, w, start, end), w, start)
    finalize(plan, root)
    from enemy_aim_changes import generate, review
    review(root, generate(plan, root, work), read(decisions) if decisions else ())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("v24", "v34", "work", "root"):
        parser.add_argument("--"+opt, required=True, type=Path)
    parser.add_argument("--decisions", type=Path, help="Optional post-hoc visual review CSV")
    run(**vars(parser.parse_args()))
