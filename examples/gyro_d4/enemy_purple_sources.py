"""Offline inventory only. Keep the sealed test days and all assigned IDs out of decoding."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import cv2 as cv
import numpy as np

from enemy_io import source
from enemy_training_audit import consensus, hue_group, sources
from enemy_validation import read, require, write
from enemy_weak import _teams


# Earlier frame extractions and legacy trial footage outside the model manifests.
LEGACY = set("""20221203-135330 20230107-160343 20231208-224826 20231218-002139
20240101-150740 20240101-151655 20240102-215327 20240102-215810 20240102-221937
20240102-224714 20240102-225322 20240106-110633 20240107-232705""".split())


def inventory(manifest, roots):
    sources(manifest)  # Verify the complete v34 manifest before globbing.
    rows = read(manifest)
    return discover(rows, roots)


def discover(rows, roots):
    excluded = {r["recording"] for r in rows} | LEGACY
    blocked = {int(r["bytes"]) for r in rows}
    sealed = {r["recording"][:8] for r in rows if r["role"] == "reserved"}
    validation = {r["recording"][:8] for r in rows if r["role"] in ("validation", "previous")}
    for root in roots:
        frame = root / "frame"
        if frame.is_dir() and not frame.is_symlink():
            excluded.update(p.name for p in frame.iterdir())
    found, reasons = {}, Counter()
    for root in roots:
        require(root.is_dir() and not root.is_symlink(), "Local directory required")
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in (".mp4", ".mov", ".m4v"):
                continue
            name = path.stem
            if name in excluded:
                reasons["assigned_or_legacy"] += 1
            elif name[:8] in sealed:
                reasons["sealed_day"] += 1
            elif not re.fullmatch(r"\d{8}-\d{6}", name):
                reasons["non_original"] += 1
            elif path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                reasons["link_or_invalid"] += 1
            elif path.stat().st_size in blocked or name in found:
                reasons["possible_copy"] += 1
            else:
                size = path.stat().st_size
                blocked.add(size)
                role = "same_day" if name[:8] in validation else "separate"
                found[name] = (path, role, size)
    return found, reasons


def capture(path, seconds, width, height):
    vf = "scale=1920:1080:flags=bilinear," if (width, height) != (1920, 1080) else ""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-noautorotate", "-ss", str(seconds),
           *source(path), "-map", "0:v:0", "-frames:v", "1", "-an", "-sn",
           "-vf", vf + "crop=1920:110:0:0", "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    data = subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=35)
    if len(data) != 1920*110*3:
        return None
    return _teams(np.frombuffer(data, np.uint8).reshape(110, 1920, 3))


def screen(entry):
    path, role, size = entry
    info = dict(recording=path.stem, role=role, bytes=size, width=None, height=None, duration=None,
                sampled=0, readable=0, purple=0, yellow=0, ink="unknown", status="unreadable")
    shots = []
    try:
        stream, = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,duration", "-of", "json", *source(path)],
            stderr=subprocess.PIPE, timeout=15))["streams"]
        w, h, duration = stream["width"], stream["height"], float(stream["duration"])
        info.update(width=w, height=h, duration=duration)
        if w*9 != h*16 or duration <= 0:
            info["status"] = "format"
            return info, shots
        for i in range(7):
            t = round(duration*(i+.5)/7, 4)
            pair = capture(path, t, w, h)
            own, enemy = pair or (None, None)
            shots.append(dict(recording=path.stem, seconds=t, own_h=own, enemy_h=enemy,
                              hud=hue_group(enemy)))
        counts = Counter(r["hud"] for r in shots)
        info.update(sampled=len(shots), readable=len(shots)-counts["unknown"],
                    purple=counts["purple"], yellow=counts["yellow"], status="insufficient")
        try:
            info.update(ink=consensus(shots)["ink"], status="ok")
        except ValueError:
            pass
    except (subprocess.SubprocessError, ValueError, KeyError):
        info["status"] = "unreadable"
    return info, shots


def keyframes(path):
    """Second look at unresolved HUDs. Never infer an enemy colour from a single icon."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-noautorotate", "-skip_frame", "nokey",
           *source(path), "-map", "0:v:0", "-an", "-sn", "-vf",
           "scale=1920:1080:flags=bilinear,crop=1920:110:0:0", "-fps_mode", "passthrough",
           "-pix_fmt", "bgr24", "-threads", "1", "-f", "rawvideo", "pipe:1"]
    counts = Counter()
    pairs = []
    length = 1920 * 110 * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        for buf in iter(lambda: proc.stdout.read(length), b""):
            require(len(buf) == length, "Short HUD frame")
            own, enemy = _teams(np.frombuffer(buf, np.uint8).reshape(110, 1920, 3)) or (None, None)
            counts[hue_group(enemy)] += 1
            pairs.append(dict(hud=hue_group(enemy), own_h=own, enemy_h=enemy))
        status = proc.wait()
    ink = "unknown"
    if not status:
        try:
            ink = consensus(pairs)["ink"]
        except ValueError:
            pass
    return dict(recording=path.stem, frames=len(pairs), readable=len(pairs)-counts["unknown"],
                purple=counts["purple"], yellow=counts["yellow"], ink=ink, exit_code=status)


def recheck(manifest, roots, out):
    found, _ = inventory(manifest, roots)
    sample = read(out / "recordings.csv")
    require({r["recording"] for r in sample} == found.keys(), "Inventory mismatch")
    checks = []
    for r in sample:
        if r["status"] == "insufficient":
            path, role, size = found[r["recording"]]
            require((r["role"], int(r["bytes"])) == (role, size), "Source changed")
            entry = keyframes(path)
            checks.append(entry)
            if entry["readable"] or entry["exit_code"] or len(checks) % 20 == 0:
                print(len(checks), entry, flush=True)
    write(out / "keyframes.csv", checks)


def run(manifest, roots, out):
    found, reasons = inventory(manifest, roots)
    print("inventory", len(found), reasons, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(1)
    rows, samples = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row, shots in pool.map(screen, sorted(found.values(), key=lambda x: (x[1], x[0].stem))):
            print(row["recording"], row["role"], row["width"], row["duration"],
                  row["ink"], row["purple"], row["readable"], row["status"], flush=True)
            rows.append(row)
            samples.extend(shots)
    write(out / "recordings.csv", rows)
    write(out / "hud.csv", samples)
    (out / "excluded.json").write_text(json.dumps(reasons, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", dest="roots", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recheck", action="store_true")
    args = vars(parser.parse_args())
    action = recheck if args.pop("recheck") else run
    action(**args)
