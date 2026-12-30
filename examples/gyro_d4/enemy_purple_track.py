"""Count v31 corroborated examples in purple recordings. No training or validation inputs."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv

from enemy_context import extract, verify_strip
from enemy_pseudo import digest, load, teacher
from enemy_purple_scan import WEIGHTS
from enemy_purple_sources import inventory
from enemy_review import rectangle
from enemy_small import observe, OFFSETS
from enemy_small_track import corroborated
from enemy_training_audit import hue_group
from enemy_validation import require


def seed(frame):
    """Same new-anchor path as enemy_small.seeds (no old task labels)."""
    choices = [b for b in frame["boxes"] if b["confidence"] >= .10
               and not b["marker"] and not b["device"]
               and b["enemy"] >= .12 and b["own"] < b["enemy"]
               and 24 <= b["height"] < 100]
    if len(choices) == 1:
        b, = choices
        x, y, u, v = rectangle(b["box"])
        if u-x >= 16 and 24 <= v-y < 100:
            return b
    return None


def anchors(folder, name, size):
    require(not folder.is_symlink(), "Unexpected link")
    data = load(folder / "candidates.json")
    require((data["recording"], data["step"], data["bytes"]) == (name, 24, size), "Wrong scan")
    result = {}
    previous = -1
    for i, item in enumerate(data["frames"]):
        n = item["frame"]
        require(type(n) is int and n % 24 == 0 and previous < n <= (data["sampled"]-1)*24
                and item["filename"] == f"{name}_{n:06d}.jpg", "Invalid frame index")
        previous = n
        if n < 11 or hue_group(item["colors"][1]) != "purple":
            continue
        candidate = seed(item)
        if candidate is not None:
            path = folder / item["filename"]
            require(not path.is_symlink(), "Linked candidate")
            result[n] = dict(recording=name, frame=n, filename=path.name, task_frame=i,
                             sha256=digest(path), pts=item["pts"], seed=candidate["box"],
                             confidence=candidate["confidence"], agreed=False)
    return data, result


def decode(path, rows, frames):
    return extract(path, rows, frames, offsets=OFFSETS) if rows else []


def process(path, role, size, scan, frames, out, full, patch):
    name = path.stem
    data, rows = anchors(scan / name, name, size)
    require(not path.is_symlink() and path.stat().st_size == size, "Recording changed")
    print("Tracking", name, len(rows), flush=True)
    audit, supported = [], []
    # A separately decoded strip may be ready. Verify all frame hashes and the
    # v25 anchor before using it, just as for a strip decoded in this process.
    cache = out / (name + ".strips.json")
    strips = load(cache) if cache.exists() else decode(path, rows, frames)
    require(len(strips) == len(rows), "Incomplete strips")
    for record, row in zip(strips, rows.values(), strict=True):
        verify_strip(record, row, frames, offsets=OFFSETS)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = workers.map(lambda row: observe(row, frames, full, patch), rows.values())
        for record, row, tracks in zip(strips, rows.values(), results, strict=True):
            for track in tracks:
                require(track["anchor"] == row["filename"], "Mismatched anchor")
                supported.extend(corroborated(track, record["strip"]))
            audit.append(dict(**record, tracks=tracks))
            if len(audit) % 10 == 0:
                print(name, len(audit), "supported", len(supported), flush=True)
    result = dict(recording=name, role=role, bytes=size, sampled=data["sampled"],
                  screened=len(data["frames"]), scan_sha256=digest(scan / name / "candidates.json"),
                  anchors=list(rows.values()), windows=audit, supported=supported)
    with (out / (name + ".json")).open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    print("Finished", name, len(rows), len(supported), flush=True)


def run(manifest, roots, names, weights, crop_weights, work, out, prepare=False):
    found, _ = inventory(manifest, roots)
    require(len(names) == len(set(names)) and all(n in found for n in names), "Ineligible source")
    frames = out / "frames"
    frames.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    if prepare:
        for name in names:
            path, _, size = found[name]
            _, rows = anchors(work / name, name, size)
            with (out / (name + ".lock")).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if (out / (name + ".json")).exists():
                    continue
                strips = decode(path, rows, frames)
                cache = out / (name + ".strips.json")
                temp = out / (name + ".strips.partial")
                with temp.open("x", encoding="utf-8") as f:
                    json.dump(strips, f, allow_nan=False)
                temp.replace(cache)
        return
    full = teacher(weights, 640, dict(weights=WEIGHTS))
    patch = teacher(crop_weights, 320, dict(weights=WEIGHTS))
    for name in names:
        with (out / (name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            process(*found[name], work, frames, out, full, patch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", dest="roots", type=Path, action="append", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    for field in ("weights", "crop-weights", "work", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Only decode and cache the 23-frame strips")
    run(**vars(parser.parse_args()))
