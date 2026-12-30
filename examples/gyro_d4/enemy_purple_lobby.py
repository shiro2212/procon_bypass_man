"""Inspect every frame of v37's unresolved separate-day archive, offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from enemy_io import source
from enemy_purple_sources import inventory
from enemy_training_audit import checked
from enemy_validation import read, require, unique, write
from enemy_weak import _teams


REFERENCE = "20240114-231530"
RECORDINGS = "d468814d8910b150029869649a399c29f1d12e8cfd5a5939a30e7b04082ddf1b"
KEYFRAMES = "e4030be23b3d28af0ac6d8bbef733bebad83f8ca7e8778e2c61f66d6dd4be12f"
ITEMS = "9a7e3073424c2385200850b9d184f55a681fe364c4f6f5079d1ca65be92a92f7"
# Only for describing menu text in this report. Not a detector threshold.
MIN_CORRELATION = .80
SHAPE = (82, 780 + 128 + 128, 3)


def table(path, digest):
    checked(path, digest)
    return read(path)


def unresolved(rows, retries, found):
    second = unique(retries, lambda r: r["recording"])
    result = {}
    for name, r in unique(rows, lambda r: r["recording"]).items():
        if r["role"] != "separate" or r["status"] != "insufficient":
            continue
        k = second[name]
        require(r["ink"] == k["ink"] == "unknown" and r["readable"] == k["readable"] == "0"
                and r["sampled"] == "7" and int(k["frames"]) > 0 and k["exit_code"] == "0",
                "Not an unresolved recording")
        path, role, size = found[name]
        require(role == "separate" and path.stem == name and size == int(r["bytes"]),
                "Reassigned or changed recording")
        result[name] = (path, r)
    return result


def inputs(manifest, roots, v37):
    rows = table(v37 / "survey/recordings.csv", RECORDINGS)
    retries = table(v37 / "survey/keyframes.csv", KEYFRAMES)
    found, _ = inventory(manifest, roots)
    picks = unresolved(rows, retries, found)
    require(len(picks) == 99 and REFERENCE in picks, "Incomplete v37 inventory")
    return picks


def probe(path, row):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,nb_frames", "-of", "json", *source(path)], timeout=30)
    stream, = json.loads(data)["streams"]
    require(all(str(stream[k]) == row[k] for k in ("width", "height"))
            and abs(float(stream["duration"])-float(row["duration"])) < .0001
            and int(stream["nb_frames"]) > 0, "Stream metadata changed")
    return int(stream["nb_frames"])


def labels(parts):
    # Two independent text locations, excluding buttons and panel edges.
    lobby = parts[18:64, 784:904]
    custom = parts[18:66, 912:1032]
    return tuple(cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in (lobby, custom))


def regions(image):
    require(image.shape == (1080, 1920, 3), "Expected an HD still")
    return np.hstack([image[28:110, 570:1350], image[914:996, 1724:1852], image[986:1068, 1680:1808]])


def inspect(parts, ref, canvas):
    canvas[28:110, 570:1350] = parts[:, :780]
    pair = _teams(canvas)
    lobby, custom = (float(cv.matchTemplate(x, y, cv.TM_CCOEFF_NORMED)[0, 0])
                     for x, y in zip(labels(parts), ref))
    own, enemy = pair or (None, None)
    return dict(lobby=round(lobby, 6), custom=round(custom, 6),
                menu=min(lobby, custom) >= MIN_CORRELATION,
                both_teams=pair is not None, own_h=own, enemy_h=enemy)


def capture(path, seconds):
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-noautorotate", "-ss", str(seconds),
        *source(path), "-map", "0:v:0", "-frames:v", "1", "-an", "-sn",
        "-vf", "scale=1920:1080:flags=bilinear", "-pix_fmt", "bgr24", "-threads", "1",
        "-f", "rawvideo", "pipe:1"], timeout=40)
    return np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)


def scan(path, row, ref, out):
    expected = probe(path, row)
    scale = "" if row["width"] == "1920" else "scale=1920:1080:flags=bilinear,"
    # Give the three crops a shared, increasing frame index. Never resample the input.
    filters = ("[0:v:0]" + scale + "settb=1/60,setpts=N,split=3[a][b][c];"
               "[a]crop=780:82:570:28[t];[b]crop=128:82:1724:914[l];"
               "[c]crop=128:82:1680:986[d];[t][l][d]hstack=inputs=3[out]")
    # Include encoded samples marked for trimming in the MP4 edit list.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-noautorotate",
           "-ignore_editlist", "1", *source(path),
           "-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[out]",
           "-an", "-sn", "-fps_mode", "passthrough", "-enc_time_base", "1:60",
           "-pix_fmt", "bgr24", "-threads", "1",
           "-f", "rawvideo", "pipe:1"]
    rows = []
    length = int(np.prod(SHAPE))
    canvas = np.zeros((110, 1920, 3), np.uint8)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i, buf in enumerate(iter(lambda: proc.stdout.read(length), b"")):
            require(len(buf) == length, "Short frame")
            parts = np.frombuffer(buf, np.uint8).reshape(SHAPE)
            rows.append(dict(frame=i, **inspect(parts, ref, canvas)))
        require(proc.wait() == 0, "Failed to decode " + path.stem)
    require(len(rows) == expected, "Frame count differs " + path.stem)
    write(out / "frames" / (path.stem + ".csv"), rows)
    return summary(row, rows, expected)


def summary(row, frames, expected):
    require(len(frames) == expected > 0, "Incomplete scan")
    menu = sum(f["menu"] for f in frames)
    both = sum(f["both_teams"] for f in frames)
    lowest = min(frames, key=lambda f: min(f["lobby"], f["custom"]))
    return dict(recording=row["recording"], width=row["width"], height=row["height"],
                duration=row["duration"], expected=expected, frames=len(frames), menu=menu,
                no_menu=len(frames)-menu, both_teams=both,
                teams_without_menu=sum(f["both_teams"] and not f["menu"] for f in frames),
                min_lobby=min(f["lobby"] for f in frames), min_custom=min(f["custom"] for f in frames),
                weakest_frame=lowest["frame"],
                status="lobby" if menu == len(frames) and not both else "review")


def controls(v37, ref):
    """Unrelated match stills only, never used to choose the template or adjust thresholds."""
    items = table(v37 / "material/items.csv", ITEMS)
    canvas = np.zeros((110, 1920, 3), np.uint8)
    rows = []
    for item in items:
        if item["kind"] != "confirmed":
            continue
        name = item["filename"]
        data = checked(v37 / "material/images" / name, item["sha256"])
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        rows.append(dict(name=name, **inspect(regions(image), ref, canvas)))
    require(len(rows) == 71, "Changed controls")
    return rows


def run(manifest, roots, v37, out):
    cv.setNumThreads(1)
    selected = inputs(manifest, roots, v37)
    require(not out.exists(), "Use a new output directory")
    (out / "frames").mkdir(parents=True, exist_ok=False)
    path, row = selected[REFERENCE]
    image = capture(path, float(row["duration"])/2)
    ref = labels(regions(image))
    print("Reference", REFERENCE, [sha256(x).hexdigest() for x in ref], flush=True)
    control = controls(v37, ref)
    write(out / "controls.csv", control)
    print("Controls", len(control), sum(x["menu"] for x in control),
          sum(x["both_teams"] for x in control), flush=True)
    ordered = sorted(selected.values(), key=lambda p: -float(p[1]["duration"]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        stats = []
        for r in pool.map(lambda entry: scan(*entry, ref, out), ordered):
            stats.append(r)
            print(len(stats), r["recording"], r["frames"], r["menu"], r["both_teams"],
                  r["min_lobby"], r["min_custom"], flush=True)
    write(out / "recordings.csv", stats)
    print("Totals", {k: sum(r[k] for r in stats)
                     for k in ("frames", "menu", "no_menu", "both_teams", "teams_without_menu")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "v37", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--root", dest="roots", type=Path, action="append", required=True)
    run(**vars(parser.parse_args()))
