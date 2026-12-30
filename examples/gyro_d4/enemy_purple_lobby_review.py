"""Local gallery and cross-check of v39 frame results. Does not generate labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from enemy_io import source
from enemy_purple_lobby import inputs, summary
from enemy_training_audit import hue_group
from enemy_validation import read, require, write, unique


def event(row):
    if not row["menu"]:
        return "missing_with_color" if row["both_teams"] else "missing"
    return "color" if row["both_teams"] else "menu"


def excerpts(name, frames):
    """Keep the boundaries of each gap and the midpoint of every colour burst."""
    spans, picks = [], {len(frames)//2: "中央"}
    start = 0
    for flag, group in groupby(frames, key=event):
        batch = list(group)
        last = start + len(batch) - 1
        if flag != "menu":
            mid = (start + last)//2
            spans.append(dict(recording=name, event=flag, start=start, last=last, length=len(batch),
                              midpoint=mid, yellow_purple=sum(is_yellow_purple(r) for r in batch)))
            if flag != "color":
                for frame in (start-1, start, last, last+1, *range(start+15, last, 15)):
                    if 0 <= frame < len(frames):
                        picks[frame] = "表示なし" if start <= frame <= last else "切替前後"
            picks[mid] = {"color": "上部で2色", "missing": "表示なし",
                          "missing_with_color": "表示なし・上部で2色"}[flag]
        start = last+1
    return spans, picks


def is_yellow_purple(r):
    return (r["both_teams"] and hue_group(r["own_h"]) == "yellow"
            and hue_group(r["enemy_h"]) == "purple")


def pictures(path, picks, folder):
    indices = sorted(picks)
    select = "+".join(f"eq(n,{i})" for i in indices)
    vf = f"select='{select}',scale=640:360:flags=area"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-noautorotate",
           "-ignore_editlist", "1", *source(path),
           "-map", "0:v:0", "-an", "-sn", "-vf", vf, "-fps_mode", "passthrough",
           "-enc_time_base", "1:60000", "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    results = []
    length = 360*640*3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in indices:
            buf = proc.stdout.read(length)
            require(len(buf) == length, "Missing preview")
            pic = np.frombuffer(buf, np.uint8).reshape(360, 640, 3)
            target = folder / f"{path.stem}_{i:06}.jpg"
            require(cv.imwrite(str(target), pic, [cv.IMWRITE_JPEG_QUALITY, 92]), "Cannot save preview")
            results.append(dict(src="images/"+target.name, label=f"{picks[i]}　#{i}", frame=i,
                                sha256=sha256(target.read_bytes()).hexdigest()))
        require(not proc.stdout.read(1) and proc.wait() == 0, "Preview count mismatch")
    return sorted(results, key=lambda r: not r["label"].startswith("中央"))


def read_frames(path):
    result = []
    for i, row in enumerate(read(path)):
        require(int(row["frame"]) == i and row["menu"] in ("True", "False")
                and row["both_teams"] in ("True", "False"), "Invalid scan")
        result.append(dict(frame=i, menu=row["menu"] == "True", both_teams=row["both_teams"] == "True",
                           lobby=float(row["lobby"]), custom=float(row["custom"]),
                           own_h=float(row["own_h"]) if row["own_h"] else None,
                           enemy_h=float(row["enemy_h"]) if row["enemy_h"] else None))
    return result


def preview(path, row, out):
    frames = read_frames(out / "frames" / (path.stem + ".csv"))
    stats = summary(row, frames, int(row["expected"]))
    require({k: str(v) for k, v in stats.items()} == row, "Summary mismatch")
    spans, picks = excerpts(path.stem, frames)
    if float(row["duration"]) >= 60:
        for frac in (.06, .35, .65, .91):
            picks.setdefault(int(frac*len(frames)), "経過 " + str(round(frac*100)) + "%")
    pics = pictures(path, picks, out / "images")
    for key in ("width", "height"):
        stats[key] = int(stats[key])
    stats["duration"] = float(stats["duration"])
    return dict(**stats, pics=pics), spans


def render(out, stats, controls):
    data = json.dumps(dict(rows=stats, controls=controls), ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name("enemy_purple_lobby.html").read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "Invalid template")
    (out / "review.html").write_text(template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8")


def run(manifest, roots, v37, out):
    selected = inputs(manifest, roots, v37)
    results = unique(read(out / "recordings.csv"), lambda r: r["recording"])
    require(selected.keys() == results.keys(), "Unverified recording ID")
    (out / "images").mkdir(exist_ok=False)
    controls = read(out / "controls.csv")
    control = dict(frames=len(controls), menu=sum(r["menu"] == "True" for r in controls),
                   both_teams=sum(r["both_teams"] == "True" for r in controls))
    gallery, events = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for item, spans in pool.map(lambda name: preview(selected[name][0], results[name], out), results):
            gallery.append(item)
            events.extend(spans)
    write(out / "events.csv", events)
    write(out / "pictures.csv", [dict(recording=r["recording"], **pic) for r in gallery for pic in r["pics"]])
    render(out, gallery, control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "v37", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--root", dest="roots", type=Path, action="append", required=True)
    run(**vars(parser.parse_args()))
