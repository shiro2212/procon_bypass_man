"""Audit pre-augmentation training labels against the fixed v35 reference table offline."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import re
from statistics import median

import cv2 as cv
import numpy as np

from enemy_grid import _colors
from enemy_track import Detection
from enemy_validation import read, require, unique, write
from enemy_weak import _teams


def checked(path, expected):
    require(not path.is_symlink(), f"Unexpected link {path.name}")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Changed {path.name}")
    return data


def sources(manifest):
    checked(manifest, "88a1dd9fc1133177160a9e444240bd0d57e6f6ee9ffba30868b17a6384a4a11d")
    rows = unique(read(manifest), lambda r: r["recording"])
    base = {s: int(r["train"]) for s, r in rows.items() if r["role"] in ("development", "yolo")}
    mined = {s for s, r in rows.items() if r["role"] == "mining"}
    validation = {r["alias"]: s for s, r in rows.items() if r["role"] in ("previous", "validation")}
    require(len(base) == 12 and sum(base.values()) == 1878 and len(mined) == 4
            and set(validation) == set("CDEFGHI"), "Invalid v34 split")
    return base, mined, validation


def recording(name, allowed, *, base):
    prefix = r"job\d+_" if base else ""
    match = re.fullmatch(prefix + r"(\d{8}-\d{6})_\d{6}\.jpg", name)
    require(match and match[1] in allowed, f"Unexpected training frame {name}")
    return match[1]


def yolo_boxes(text):
    boxes = []
    for record in text.splitlines():
        label, x, y, w, h = map(float, record.split())
        require(label == 0 and w > 0 and h > 0 and w/2 <= x <= 1-w/2 and h/2 <= y <= 1-h/2,
                "Invalid enemy label")
        boxes.append(((x-w/2)*1920, (y-h/2)*1080, (x+w/2)*1920, (y+h/2)*1080))
    require(len(set(boxes)) == len(boxes), "Repeated box")
    return boxes


def original(dataset, allowed):
    images = dataset / "images/train"
    labels = dataset / "labels/train"
    require(not images.is_symlink() and not labels.is_symlink(), "Unexpected train link")
    files = sorted(images.glob("*.jpg"))
    require({p.stem for p in files} == {p.stem for p in labels.glob("*.txt")}, "Unpaired train split")
    ids = [recording(p.name, allowed, base=True) for p in files]
    require(Counter(ids) == allowed, "Changed train inventory")
    for path, rec in zip(files, ids):
        label = labels / (path.stem + ".txt")
        require(not label.is_symlink() and not path.is_symlink(), "Unexpected file link")
        text = label.read_bytes()
        yield rec, path, yolo_boxes(text.decode()), "base", sha256(text).hexdigest(), None


def additions(folder, allowed):
    positives = json.loads(checked(folder / "selected.json",
                                   "2456409ffb82ccab2a1d77c833a1b971e823bb5031f6b7a55cdae26991ddf08b"))
    negatives = json.loads(checked(folder / "negatives.json",
                                   "37ecc49a6fc328b2ec28efaa24fb0e58d341157afd9b0427e22bcbb575ff6f01"))
    require(len(positives) == 29 and len(negatives) == 12, "Unexpected v31 split")
    unique(positives + negatives, lambda r: r["filename"])
    for i, row in enumerate(positives + negatives):
        name = row["filename"]
        rec = recording(name, allowed, base=False)
        path = folder / "images" / rec / name
        require(not path.parent.is_symlink() and not path.is_symlink(), "Unexpected v31 link")
        source = "inherited" if i < 6 else "small" if i < 29 else "negative"
        require(len(row["boxes"]) == int(i < 29), "Unexpected v31 boxes")
        yield rec, path, row["boxes"], source, None, row["sha256"]


def hue_group(hue):
    if hue is None:
        return "unknown"
    if 15 <= hue <= 45:
        return "yellow"
    if 110 <= hue <= 155:
        return "purple"
    return "other"


def band(height):
    return "<28" if height < 28 else "28-74" if height < 75 else "75+"


def describe(box):
    x, y, u, v = box
    require(0 <= x < u <= 1920 and 0 <= y < v <= 1080, "Off-screen box")
    # Suppress binary cancellation at exact cutoffs, without rounding labels to pixels.
    height = round(v-y, 8)
    return dict(x1=x, y1=y, x2=u, y2=v, height=height, size=band(height))


def pool(batch, allowed):
    path = batch / "manifest.csv"
    checked(path, "eff6266ae35639ba6da4ef04c7da40c690770d1790dc1cc6af98e12b74b0e37a")
    for row in read(path):
        rec = recording(row["filename"], allowed, base=False)
        require(row["recording"] == rec, "Inconsistent v25 source")
        image = batch / "images" / rec / row["filename"]
        require(not image.parent.is_symlink() and not image.is_symlink(), "Unexpected pool link")
        yield rec, image, [], "pool", None, row["sha256"]


def observe(record):
    rec, path, boxes, source, label_hash, expected = record
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    require(expected is None or digest == expected, f"Changed {path.name}")
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    require(image is not None and image.shape == (1080, 1920, 3), "Expected full HD")
    teams = _teams(image)
    own, enemy = teams or (None, None)
    split = source if source in ("base", "pool") else "v31"
    frame = dict(split=split, source=source, recording=rec, filename=path.name,
                 sha256=digest, label_sha256=label_hash, boxes=len(boxes) if split != "pool" else None,
                 own_h=own, enemy_h=enemy, hud=hue_group(enemy))
    items = []
    for i, box in enumerate(boxes, 1):
        coords = describe(box)
        x, y, u, v = map(round, box)
        require(x < u and y < v, "Empty training box")
        value = image[y:v, x:u].max(axis=2)
        ink = _colors(image, Detection(box, None), teams)[0] if teams else None
        items.append(dict(target=i, **coords, bright=float(np.mean(value > 175)),
                          dark=float(np.mean(value < 75)), enemy=ink))
    return frame, items


def consensus(frames):
    """Require a stable, complementary HUD pair before using a recording's colour."""
    pairs = Counter((hue_group(r["own_h"]), r["hud"]) for r in frames if r["hud"] != "unknown")
    available = sum(pairs.values())
    require(available >= 3 and 2*available >= len(frames), "Insufficient HUD evidence")
    (own, ink), count = pairs.most_common(1)[0]
    require({own, ink} == {"yellow", "purple"} and 10*count >= 9*available,
            "Inconsistent team pair")
    return dict(ink=ink, frames=len(frames), readable=available, agreeing=count,
                median_own_h=median(r["own_h"] for r in frames if r["hud"] != "unknown"),
                median_enemy_h=median(r["enemy_h"] for r in frames if r["hud"] != "unknown"))


def training(records):
    groups = defaultdict(list)
    for frame, items in records:
        groups[frame["split"], frame["recording"]].append((frame, items))
    frames, boxes, videos = [], [], []
    for (split, rec), group in sorted(groups.items()):
        stats = consensus([f for f, _ in group])
        videos.append(dict(split=split, recording=rec, **stats,
                           positive_frames=sum(bool(items) for _, items in group) if split != "pool" else None,
                           boxes=sum(len(items) for _, items in group) if split != "pool" else None))
        for frame, items in group:
            frames.append(dict(**frame, ink=stats["ink"]))
            for item in items:
                boxes.append(dict(split=split, source=frame["source"], recording=rec, filename=frame["filename"],
                                  ink=stats["ink"], hud=frame["hud"], **item, raw15=None, result=None))
    return frames, boxes, videos


def key(r):
    return (r["window"], int(r["frame"]), *(float(r[k]) for k in ("x1", "y1", "x2", "y2")))


def references(folder, aliases):
    colors = folder / "reference-color.csv"
    targets = folder / "analysis/targets.csv"
    checked(colors, "d27bce435da96c881cdc139f704a51654bae780fd76517f2e49f6e4df64b0015")
    checked(targets, "e1e27393a4db73619ddc779d645085afefa48275d72744f00677e3abc6116a1d")
    lut = unique(read(colors), key)
    boxes = []
    for r in read(targets):
        window, frame, *box = key(r)
        color = lut.pop(key(r))
        require(window[0] == r["alias"] and color["color"] in (r["ink"], "unknown"), "v35 mismatch")
        metrics = {k: float(color[k]) if color[k] else None for k in ("bright", "dark", "enemy")}
        boxes.append(dict(split="v35", source=r["alias"], recording=aliases[r["alias"]],
                          filename=f"{window}-{frame}.png", ink=r["ink"], hud=color["color"],
                          target=int(r["target"]), **describe(box), **metrics,
                          raw15=float(r["raw_best"] or 0) >= .15, result=r["result"]))
    require(not lut and len(boxes) == 80, "Incomplete v35 join")
    return boxes


def measurements(rows):
    """V is the brightest RGB channel, measured inside each labelled rectangle."""
    values = [r["bright"] for r in rows if r["bright"] is not None]
    summary = dict(boxes=len(rows), recordings=len({r["recording"] for r in rows}),
                   frames=len({r["filename"] for r in rows}), measured=len(values),
                   hud_agrees=sum(r["ink"] == r["hud"] for r in rows))
    summary["min_height"] = min((r["height"] for r in rows), default=None)
    for k in ("height", "bright", "dark", "enemy"):
        observed = [r[k] for r in rows if r[k] is not None]
        summary["median_" + k] = median(observed) if observed else None
    for percentage in (10, 15, 20, 25, 30):
        summary[f"bright_below_{percentage}"] = sum(x < percentage/100 for x in values)
    validation = [r for r in rows if r["raw15"] is not None]
    summary["raw15"] = sum(r["raw15"] for r in validation) if validation else None
    summary["detected"] = sum(r["result"] == "detected" for r in validation) if validation else None
    return summary


def summarize(boxes):
    for split in ("base", "v31", "v35"):
        for ink in ("all", "purple", "yellow"):
            group = [r for r in boxes if r["split"] == split and ink in ("all", r["ink"])]
            for size in ("all", "<28", "28-74", "75+"):
                rows = [r for r in group if size in ("all", r["size"])]
                yield dict(split=split, ink=ink, size=size, **measurements(rows))


def by_recording(boxes):
    """Disclose recording-level variation and the two ends of the 28–74 px band."""
    groups = defaultdict(list)
    for row in boxes:
        groups[row["split"], row["recording"]].append(row)
    for (split, name), group in sorted(groups.items()):
        for size, lo, hi in (("all", 0, 1081), ("<28", 0, 28), ("28-74", 28, 75),
                             ("<50", 0, 50), ("50-74", 50, 75), ("75+", 75, 1081)):
            rows = [r for r in group if lo <= r["height"] < hi]
            yield dict(split=split, recording=name, ink=group[0]["ink"], size=size,
                       **measurements(rows))


def coverage(boxes):
    """Use original, unaugmented labels to locate gaps, without tuning detector gates."""
    for ink in ("purple", "yellow"):
        group = [r for r in boxes if r["ink"] == ink]
        base_min = min(r["height"] for r in group if r["split"] == "base")
        for subset in ("base", "v31", "v35", "H", "I"):
            if ink == "yellow" and subset in ("H", "I"):
                continue
            part = [r for r in group if subset in (r["split"], r["source"])]
            for size, test in (
                ("all", lambda r: True),
                ("below_base_min", lambda r: r["height"] < base_min),
                ("<50", lambda r: r["height"] < 50),
                ("50-74", lambda r: 50 <= r["height"] < 75),
                ("75+", lambda r: r["height"] >= 75),
                ("28-74", lambda r: r["size"] == "28-74"),
                ("28-74_bright<20%", lambda r: r["size"] == "28-74" and r["bright"] is not None
                 and r["bright"] < .2),
                ("28-74_bright>=20%", lambda r: r["size"] == "28-74" and r["bright"] is not None
                 and r["bright"] >= .2),
            ):
                yield dict(subset=subset, ink=ink, base_min=base_min, selection=size,
                           **measurements([r for r in part if test(r)]))


def check_frame_set(frames):
    unique(frames, lambda f: (f["split"], f["filename"]))
    base = sorted((f for f in frames if f["split"] == "base"), key=lambda f: f["filename"])
    inventory = "".join(f"{r['filename']} {r['sha256']} {r['label_sha256']}\n" for r in base)
    require(sha256(inventory.encode()).hexdigest() ==
            "eef0ce1e30734b8cad85c1d9863ce99fa7488fafe675c5a9913e29fa668e69e7", "Changed base split")
    require(Counter(r["split"] for r in frames) == {"base": 1878, "pool": 175, "v31": 41},
            "Incomplete frame set")
    unique((r for r in frames if r["boxes"]), lambda f: f["sha256"])


def report(boxes):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    fields = ("filename", "source", "split", "target", "ink", "height", "bright", "raw15", "result")
    data = [{k: row[k] for k in fields} for row in boxes]
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__BOX_DATA__", payload)


def run(dataset, batch, training31, manifest, diagnosis, out):
    require(not out.exists(), "Use a new output folder")
    base, mined, aliases = sources(manifest)
    refs = references(diagnosis, aliases)
    inputs = list(chain(original(dataset, base), additions(training31, mined), pool(batch, mined)))
    cv.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as workers:
        frames, boxes, videos = training(workers.map(observe, inputs))
    check_frame_set(frames)
    require(Counter(b["source"] for b in boxes) == {"base": 254, "inherited": 6, "small": 23},
            "Unexpected training labels")
    boxes.extend(refs)
    out.mkdir(parents=True)
    write(out / "frames.csv", frames)
    write(out / "recordings.csv", videos)
    write(out / "boxes.csv", boxes)
    write(out / "summary.csv", list(summarize(boxes)))
    write(out / "sizes.csv", list(by_recording(boxes)))
    write(out / "coverage.csv", list(coverage(boxes)))
    (out / "review.html").write_text(report(boxes), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "batch", "training31", "manifest", "diagnosis", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(**vars(parser.parse_args()))
