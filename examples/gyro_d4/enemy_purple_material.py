"""Summarise possible training material; do not generate training labels or modify models."""
import argparse
import json
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np

from enemy_context import verify_strip
from enemy_mine import validate_sources
from enemy_pseudo import digest, load
from enemy_purple_sources import inventory
from enemy_purple_track import OFFSETS, anchors
from enemy_small_track import corroborated, diversify
from enemy_training_audit import checked
from enemy_validation import read, require, unique, write
from enemy_weak import _hue_distance, _teams


def light(image, box):
    """Inside the label and in a surrounding ring, clipped at the frame boundaries."""
    x, y, u, v = map(round, box)
    h, w = image.shape[:2]
    require(0 <= x < u <= w and 0 <= y < v <= h, "Empty measurement")
    dx, dy = max(1, round((u-x)/2)), max(1, round((v-y)/2))
    left, top = max(0, x-dx), max(0, y-dy)
    area = image[top:min(h, v+dy), left:min(w, u+dx)]
    hsv = cv.cvtColor(area, cv.COLOR_BGR2HSV)
    mask = np.ones(hsv.shape[:2], dtype=bool)
    mask[y-top:v-top, x-left:u-left] = False
    require(mask.any(), "No surrounding ring")
    value = hsv[:, :, 2]
    bright = float(np.mean(value[~mask] > 175))
    background = float(np.mean(value[mask] > 175))
    teams = _teams(image)
    purple = None
    if teams is not None and 110 <= teams[1] <= 155:
        hue, sat, val = hsv[mask].T
        purple = float(np.mean((sat >= 100) & (val >= 76) & (_hue_distance(hue.astype(float), teams[1]) < 15)))
    return dict(bright=bright, background=background, background_purple=purple)


def distribution(items):
    values = [r["bright"] for r in items]
    bg = [r["background"] for r in items]
    return dict(count=len(items), within_cap=sum(bool(r.get("within_cap")) for r in items)
                if items and items[0]["kind"] == "confirmed" else None, sources=len({r["recording"] for r in items}),
                origins=len({r["anchor"] for r in items}),
                below50=sum(r["height"] < 50 for r in items),
                min_height=min((r["height"] for r in items), default=None),
                median_bright=median(values) if values else None,
                median_background=median(bg) if bg else None,
                low=sum(v < .2 for v in values), medium=sum(.2 <= v < .5 for v in values),
                high=sum(v >= .5 for v in values),
                bg_low=sum(v < .2 for v in bg), bg_medium=sum(.2 <= v < .5 for v in bg),
                bg_high=sum(v >= .5 for v in bg))


def outline(rows, role, name):
    subset = [r for r in rows if r["role"] == role and name in (r["recording"], "all")]
    for kind in ("anchor", "confirmed"):
        for size in ("all", "<50", "50+"):
            group = [r for r in subset if r["kind"] == kind
                     and (size == "all" or (r["height"] < 50) == (size == "<50"))]
            yield dict(role=role, recording=name, kind=kind, size=size, **distribution(group))


def selections(survey, manifest, roots, inventory24):
    found, _ = inventory(manifest, roots)
    records = unique(read(survey / "recordings.csv"), lambda r: r["recording"])
    extra = unique(read(survey / "keyframes.csv"), lambda r: r["recording"])
    require(found.keys() == records.keys() and
            {n for n, r in records.items() if r["status"] == "insufficient"} == extra.keys(),
            "Inventory changed after HUD scan")
    for name, row in records.items():
        path, role, size = found[name]
        require(row["role"] == role and int(row["bytes"]) == size, "Wrong recording role or size")
        if name in extra and extra[name]["ink"] != "unknown":
            require(extra[name]["exit_code"] == "0", "Incomplete keyframes")
            row["ink"] = extra[name]["ink"]
        if row["ink"] == "purple" and role == "separate":
            validate_sources(read(inventory24 / "manifest.csv"), load(inventory24 / "plan.json"), [path])
    # Optional game title readings are descriptive only, not source-selection criteria.
    titles = survey / "stages.csv"
    if titles.exists():
        for item in read(titles):
            name = item["recording"]
            require(name in records and records[name]["ink"] == "purple", "Unexpected stage row")
            records[name]["stage"] = item["stage"]
    return records


def evidence(row, work, proof):
    name = row["recording"]
    folder = work / name
    data, seeds = anchors(folder, name, int(row["bytes"]))
    result = load(proof / (name + ".json"))
    require(result["recording"] == name and result["role"] == row["role"]
            and result["anchors"] == list(seeds.values())
            and result["scan_sha256"] == digest(folder / "candidates.json"), "Stale track results")
    origin, pool = [], []
    for a, window in zip(seeds.values(), result["windows"], strict=True):
        verify_strip(window, a, proof / "frames", offsets=OFFSETS)
        origin.append(dict(filename=a["filename"], anchor=a["filename"], sha256=a["sha256"],
                           quality=a["confidence"], boxes=[a["seed"]], pts=a["pts"], witness_score=0.))
        for track in window["tracks"]:
            require(track["anchor"] == a["filename"], "Wrong window")
            pool.extend(corroborated(track, window["strip"]))
    require(pool == result["supported"], "Support mismatch")
    stats = dict(recording=name, role=row["role"], stage=row.get("stage", ""), sampled=data["sampled"],
                 screened=len(data["frames"]), crop_calls=sum(f["crop_calls"] for f in data["frames"]),
                 anchors=len(origin), anchors_below50=sum(s["seed"][3]-s["seed"][1] < 50 for s in seeds.values()),
                 raw_support=len(pool), distinct_support=len({x["sha256"] for x in pool}))
    return origin, pool, stats


def copy_item(candidate, role, kind, frames, pictures):
    name = candidate["filename"]
    payload = checked(frames / name, candidate["sha256"])
    image = cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_COLOR)
    require(image is not None and image.shape == (1080, 1920, 3), "Invalid frame")
    box, = candidate["boxes"]
    target = pictures / name
    if target.exists():
        require(digest(target) == candidate["sha256"], "Image collision")
    else:
        target.write_bytes(payload)
    return dict(recording=name.split("_")[0], role=role, kind=kind, filename=name,
                anchor=candidate["anchor"], pts=candidate["pts"], box=box, height=box[3]-box[1],
                quality=candidate["quality"], **light(image, box), sha256=candidate["sha256"],
                pic="images/" + name)


def matches(records):
    return [name for name, r in records.items() if r["ink"] == "purple"
            and (int(r["width"]), int(r["height"])) == (1920, 1080)]


def run(manifest, roots, inventory24, survey, training31, work, proof, out, models=None):
    records = selections(survey, manifest, roots, inventory24)
    old = json.loads(checked(training31 / "selected.json",
                             "2456409ffb82ccab2a1d77c833a1b971e823bb5031f6b7a55cdae26991ddf08b"))
    old += json.loads(checked(training31 / "negatives.json",
                              "37ecc49a6fc328b2ec28efaa24fb0e58d341157afd9b0427e22bcbb575ff6f01"))
    require(not out.exists(), "Use a new output folder")
    targets = matches(records)
    if models and targets:
        from enemy_purple_scan import scan_sources
        from enemy_purple_track import run as track
        require(not work.exists() and not proof.exists(), "Use fresh scan and proof paths")
        scan_sources(manifest, roots, targets, *models, work)
        track(manifest, roots, targets, *models, work, proof)
    pictures = out / "images"
    pictures.mkdir(parents=True)
    stats, items, summary, support = [], [], [], {}
    for role in ("separate", "same_day"):
        # Independent pools. Held examples cannot compete with eligible ones.
        names = [n for n in targets if records[n]["role"] == role]
        origin, pool = [], []
        for name in sorted(names):
            raw, corroborated_rows, counts = evidence(records[name], work, proof)
            origin.extend(raw)
            pool.extend(corroborated_rows)
            stats.append(counts)
        frames = proof / "frames"
        # v31 keeps at most 30 positives. Review-only anchors have no training quota.
        selected = diversify(pool, old, frames, training31)
        # Also measure the available pool before the quota. The original selection
        # must be the exact prefix of this diagnostic ranking.
        measured = diversify(pool, old, frames, training31, limit=max(1, len(pool)))
        require(selected == measured[:30], "Different v31 quota or selection")
        support[role] = selected
        examples = diversify(origin, old, frames, training31, limit=max(1, len(origin)))
        for kind, rows in (("confirmed", measured), ("anchor", examples)):
            for rank, c in enumerate(rows, 1):
                box = copy_item(c, role, kind, frames, pictures)
                items.append(dict(**box, rank=rank if kind == "confirmed" else None,
                                  within_cap=(rank <= len(selected)) if kind == "confirmed" else None,
                                  witness=c.get("witness"), witness_score=c.get("witness_score") or None))
        for name in ["all", *sorted(names)]:
            summary.extend(outline(items, role, name))
    for row in stats:
        for kind in ("anchor", "confirmed"):
            group = [r for r in items if r["recording"] == row["recording"] and r["kind"] == kind]
            row[kind + "_kept"] = len(group)
            row[kind + "_below50"] = sum(r["height"] < 50 for r in group)
            if kind == "confirmed":
                row["within_cap"] = sum(r["within_cap"] for r in group)
                row["cap_below50"] = sum(r["height"] < 50 and r["within_cap"] for r in group)
                row["origins"] = len({r["anchor"] for r in group})
    write(out / "sources.csv", stats)
    write(out / "items.csv", items)
    write(out / "summary.csv", summary)
    (out / "evidence.json").write_text(json.dumps(support, indent=2, allow_nan=False))
    template = Path(__file__).with_name("enemy_purple_review.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(survey=list(records.values()), items=items), allow_nan=False)
    (out / "review.html").write_text(template.replace("__DATA__", payload.replace("<", "\\u003c")),
                                     encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", dest="roots", type=Path, action="append", required=True)
    for field in ("manifest", "inventory24", "survey", "training31", "work", "proof", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--models", nargs=2, type=Path, metavar=("FULL", "CROP"),
                        help="Perform the scan and tracking automatically instead of using a prior run")
    run(**vars(parser.parse_args()))
