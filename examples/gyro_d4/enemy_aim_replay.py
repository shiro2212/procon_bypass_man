"""File-only D4 v40. Decode only the seven frozen validation recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np

from enemy_io import source
from enemy_training_audit import checked, sources
from enemy_validation import read, require, unique, write

FULL = "714536095289e30288cbdf4120ce6d9c256138677ff06293e6393db8acb9d491"
WINDOWS = ("392fc4ba594cf8e13d4ddfa1c6a4fef6bd38a6f76c9f75444ee6d60d2149a653",
           "c624526aa1b47b9f7905fe5e3cf50e8b28009b0ce4e57813e1210d72c389a984")
STEP = 20


def windows(v24, v34):
    manifest = v34 / "extension/manifest.csv"
    _, _, aliases = sources(manifest)
    result = {}
    for path, sha in zip((v24 / "windows.csv", v34 / "extension/windows.csv"), WINDOWS):
        checked(path, sha)
        for r in read(path):
            key = r["window"]
            require(re.fullmatch("[C-I][1-4]", key) and key not in result
                    and aliases[key[0]] == r["recording"], "Only validation windows")
            start, end = int(r["start"]), int(r["end"])
            require(end-start == 900 and start-int(r["first"]) == 25, "Unexpected window")
            result[key] = (start, end)
    require(len(result) == 28, "Incomplete validation")
    return result


def locate(v34, archive, recent):
    manifest = v34 / "extension/manifest.csv"
    _, _, aliases = sources(manifest)
    entries = unique(read(manifest), lambda r: r["recording"])
    files = {}
    for alias in sorted(aliases):
        name = aliases[alias]
        row = entries[name]
        root = recent if alias == "F" else archive
        path = (root if alias == "F" else root / name[:4]) / (name+".mp4")
        require(row["role"] in ("previous", "validation") and row["alias"] == alias
                and not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(root.resolve())
                and path.stat().st_size == int(row["bytes"]), "Not the pinned validation source "+alias)
        files[alias] = path
    return files


def index(plan, alias):
    return [(w, i) for w, (start, end) in plan.items() if w[0] == alias for i in range(start-STEP, end+1)]


def decode(path, alias, plan, out):
    out.mkdir(parents=True, exist_ok=False)
    indices = index(plan, alias)
    per_window = 900 + STEP + 1
    spans = "+".join(f"between(n,{a-STEP},{b})" for w, (a, b) in plan.items() if w[0] == alias)
    # The extra frame after the end is used only for the final exposure duration.
    graph = (f"[0:v:0]select='{spans}',showinfo=checksum=0,split=2[b][c];"
             "[b]scale=960:540:flags=area,format=yuvj420p[lo];"
             f"[c]select='lt(mod(n,{per_window}),{per_window-1})*"
             f"not(mod(mod(n,{per_window}),{STEP}))',format=bgr24[hi]")
    command = ["ffmpeg", "-nostdin", "-v", "info", "-nostats", "-xerror", "-noautorotate",
               *source(path), "-filter_complex_threads", "2", "-filter_complex", graph,
               "-map", "[lo]", "-an", "-sn", "-fps_mode", "passthrough", "-threads", "2",
               "-q:v", "2", "-start_number", "0", str(out/"%04d.jpg"),
               "-map", "[hi]", "-an", "-sn", "-fps_mode", "passthrough", "-enc_time_base", "1:1000000",
               "-threads", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", str(out/"inputs.bgr")]
    with (out/"decode.log").open("xb") as log:
        subprocess.run(command, check=True, stderr=log)
    log = (out/"decode.log").read_text()
    num, den = map(int, re.search(r"config in time_base: (\d+)/(\d+)", log).groups())
    points = [(int(n), int(t)*num/den) for n, t in re.findall(r"\] n:\s*(\d+) pts:\s*(-?\d+)", log)]
    require(len(points) == len(indices) == len(list(out.glob("*.jpg")))
            and all(n == i and (not i or t > points[i-1][1]) for i, (n, t) in enumerate(points)),
            "Timeline error "+alias)
    require((out/"inputs.bgr").stat().st_size == 4*46*1920*1080*3, "Missing inference samples")
    write(out/"times.csv", [dict(window=w, frame=i, n=n, pts=t)
                            for (w, i), (n, t) in zip(indices, points)])
    print("decoded", alias, len(indices), flush=True)


def infer(plan, work, out, model, crop):
    from enemy_zoom_overlap import CROP_SHA, OverlapZoom, compact_crop, full_model
    cv.setNumThreads(1)
    out.mkdir(exist_ok=False, parents=True)
    full = full_model(model, FULL)
    detector, _ = compact_crop(crop, CROP_SHA)
    with OverlapZoom(detector) as zoom:
        for alias in "CDEFGHI":
            folder = work/alias
            times = read(folder/"times.csv")
            with (folder/"inputs.bgr").open("rb") as stream:
                for w, (start, end) in plan.items():
                    if w[0] != alias:
                        continue
                    rows = []
                    for i in range(start-STEP, end, STEP):
                        image = np.frombuffer(stream.read(1080*1920*3), np.uint8).reshape(1080, 1920, 3)
                        tic = perf_counter()
                        _, boxes, _ = zoom(image, full)
                        ms = (perf_counter()-tic)*1000
                        found = [[*d.box, d.score] for d in boxes if d.score >= .15]
                        rows.append(dict(window=w, frame=i, ms=ms, boxes=json.dumps(found, allow_nan=False)))
                    write(out/(w+".csv"), rows)
                    print("detected", w, sum(len(json.loads(r["boxes"])) for r in rows),
                          round(sum(r["ms"] for r in rows)/1000, 2), flush=True)
                require(not stream.read(1) and len(times) == 3684, "Unexpected input length")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("decode", "infer"))
    for key in ("v24", "v34", "work", "archive", "recent", "out", "model", "crop"):
        parser.add_argument("--"+key, type=Path, required=key in ("v24", "v34", "work"))
    args = parser.parse_args()
    plan = windows(args.v24, args.v34)
    if args.action == "decode":
        paths = locate(args.v34, args.archive, args.recent)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda k: decode(paths[k], k, plan, args.work/k), sorted(paths)))
    else:
        infer(plan, args.work, args.out, args.model, args.crop)
