"""D4 v42 replay. Select from images first, without labels or hindsight."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import cv2 as cv
import numpy as np

from enemy_aim_changes import generate
from enemy_aim_replay import windows
from enemy_aim_score import Frames, follow
from enemy_lock_replay import pinned
from enemy_lock_track import LocalTarget
from enemy_recovery_track import Recovery
from enemy_validation import read, require, unique


class ColorFrames(Frames):
    def __getitem__(self, index):
        encoded = np.fromfile(self.picture(index), np.uint8)
        color = cv.imdecode(encoded, cv.IMREAD_COLOR)
        gray = cv.imdecode(encoded, cv.IMREAD_GRAYSCALE)
        require(color is not None and color.shape == (540,960,3)
                and gray is not None and gray.shape == (540,960), "Missing replay frame")
        return gray, color


def paired(w, bounds, work, base, previous):
    start, end = bounds
    stream = unique(read(base/"detections"/(w+".csv")), lambda r:int(r["frame"]))
    require(all(r["window"] == w for r in stream.values()), "Wrong detector stream")
    inputs = {i:json.loads(r["boxes"]) for i,r in stream.items()}
    before = follow(Frames(work,w,start,end), start,end,inputs,tracker=LocalTarget())
    rows = follow(ColorFrames(work,w,start,end), start,end,inputs,tracker=Recovery())
    for a,b in zip(before,rows):
        a["window"] = b["window"] = w
        if b["box"] and a["box"]:
            require(a["box"] == b["box"] and a["id"] == b["id"], "Selection drift")
        if b["box"] and not a["box"]:
            require(b["method"] == "resume" and b["score"] is None, "Only visual returns may extend")
    old = json.loads((previous/"records"/(w+".json")).read_text())["rows"]
    require(json.loads(json.dumps(before)) == old, f"v41 changed at {w}")
    return dict(before=before, rows=rows)


def run(v24, v34, work, base, previous, root):
    plan = windows(v24, v34)
    pinned([base/"detections"/(w+".csv") for w in plan],
           "02896a197d8ca347fc2d1a1702f911760a36526219c6cfc3f9cf2f347f398c1a")
    pinned([previous/"records"/(w+".json") for w in plan],
           "e319714251f18849fd313c59b98ad6c2b2c0b879b9bae05b6d755db49323fd8c")
    pinned([previous/"clips"/(w+".mp4") for w in plan],
           "c4cd975f3aaa1f8dca2aa2ef9d94b2e11cab45bd0f58596fab360d2acbde98a6")
    cv.setNumThreads(1)
    root.mkdir()
    (root/"records").mkdir()
    (root/"clips").mkdir()
    for w,bounds in plan.items():
        log = paired(w,bounds,work,base,previous)
        data = json.dumps(log, allow_nan=False, separators=(",", ":"))
        (root/"records"/(w+".json")).write_text(data, encoding="utf-8")
        copyfile(previous/"clips"/(w+".mp4"), root/"clips"/(w+".mp4"))
    generate(plan,root,work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v24","v34","work","base","previous","root"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(**vars(parser.parse_args()))
