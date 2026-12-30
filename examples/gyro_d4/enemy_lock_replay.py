"""Replay both selectors on the same seven validation recordings and frozen v40 detections."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import cv2 as cv

from enemy_aim_changes import generate
from enemy_aim_replay import STEP, windows
from enemy_aim_score import Frames, follow
from enemy_aim_track import Target
from enemy_lock_track import LocalTarget
from enemy_validation import read, require, unique, write


def pinned(paths, expected):
    digest = sha256()
    for path in sorted(paths):
        require(not path.is_symlink(), "Unexpected input link")
        digest.update(path.name.encode())
        digest.update(sha256(path.read_bytes()).digest())
    require(digest.hexdigest() == expected, "Frozen v40 inputs changed")


def replay_window(window, bounds, work, base):
    start, end = bounds
    frames = Frames(work, window, start, end)
    records = unique(read(base/"detections"/(window+".csv")), lambda r: int(r["frame"]))
    require(all(r["window"] == window for r in records.values()), "Wrong detection window")
    inputs = {i: json.loads(r["boxes"]) for i, r in records.items()}
    # Neither target has access to the reference images or decisions.
    runs = [follow(frames, start, end, inputs, tracker=t) for t in (Target(), LocalTarget())]
    cached = json.loads((base/"records"/(window+".json")).read_text())["rows"]
    require(len(cached) == end-start+STEP, "Truncated baseline")
    for new, saved in zip(runs[0], cached):
        require(all(saved[k] == v for k, v in json.loads(json.dumps(new)).items()
                    if k not in ("audit", "method")), f"v40 changed at {window} {new['frame']}")
    for rows in runs:
        for row in rows:
            row["window"] = window
    return runs


def losses(version, rows):
    for old, row in zip(rows[STEP-1:], rows[STEP:]):
        if old["id"] is not None and old["id"] != row["id"]:
            info = row["audit"]
            yield dict(version=version, window=row["window"], frame=row["frame"], id=old["id"],
                       reason=info["stop"], peak=info.get("peak"), recovery=info.get("reject"),
                       height=old["box"][3]-old["box"][1])


def run(v24, v34, work, base, root):
    plan = windows(v24, v34)
    pinned([base/"detections"/(w+".csv") for w in plan],
           "02896a197d8ca347fc2d1a1702f911760a36526219c6cfc3f9cf2f347f398c1a")
    pinned([base/"records"/(w+".json") for w in plan],
           "77eb2dc88c0922b640515d7eccd924afef7f8ded10c9b9b9de6d25569c6e8277")
    pinned([base/"clips"/(w+".mp4") for w in plan],
           "c4cd975f3aaa1f8dca2aa2ef9d94b2e11cab45bd0f58596fab360d2acbde98a6")
    root.mkdir()
    (root/"records").mkdir()
    (root/"clips").mkdir()
    cv.setNumThreads(1)
    stops = []
    for window, bounds in plan.items():
        old, new = replay_window(window, bounds, work, base)
        stops.extend(losses(40, old))
        stops.extend(losses(41, new))
        data = json.dumps(dict(before=old, rows=new), allow_nan=False, separators=(",", ":"))
        (root/"records"/(window+".json")).write_text(data, encoding="utf-8")
        copyfile(base/"clips"/(window+".mp4"), root/"clips"/(window+".mp4"))
    write(root/"losses.csv", stops)
    generate(plan, root, work)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("v24", "v34", "work", "base", "root"):
        p.add_argument("--"+key, type=Path, required=True)
    run(**vars(p.parse_args()))
