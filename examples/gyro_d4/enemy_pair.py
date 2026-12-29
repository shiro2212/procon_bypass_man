"""Direct, paired 640px YOLO comparison on the fixed v24 validation frames."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from enemy_io import OnnxEnemy
from enemy_validation import box, match, overlap, read, require, unique, validate_split, write

ALIASES = ("C", "D", "E")
THRESHOLDS = (.15, .05, .025)
COUNTS = ("enemies", "under75", "hits", "small_hits", "boxes", "unmatched",
          "near_unclear", "touch_unclear", "empty_fp")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def schedule(inventory, images, plan):
    """Resolve the full evaluation set before opening any pixels."""
    ledger = read(inventory / "manifest.csv")
    windows = unique(read(inventory / "windows.csv"), lambda r: r["window"])
    validate_split(ledger, windows)
    validation = {a: Path(v).stem for a, v in plan["validation"].items()}
    reserved = {Path(v).stem for v in plan["reserved"]}
    require(set(validation) == set(ALIASES) and len(set(validation.values())) == 3
            and validation == {r["alias"]: r["recording"] for r in ledger if r["role"] == "validation"}
            and len(reserved) == 3 and reserved == {r["recording"] for r in ledger if r["role"] == "reserved"}
            and reserved.isdisjoint(validation.values()), "Wrong split")
    require(set(windows) == {f"{a}{j}" for a in ALIASES for j in range(1, 5)}
            and all(validation[w[0]] == r["recording"] for w, r in windows.items()),
            "Unexpected window alias")
    expected = {(w, int(r["start"]) + 30 + 120*j)
                for w, r in windows.items() for j in range(8)}
    groups = defaultdict(list)
    for label in read(inventory / "truth.csv"):
        groups[label["window"], int(label["frame"])].append(label)
    require(groups.keys() == expected, "Incomplete or off-schedule references")
    require(not images.is_symlink() and {p.name for p in images.iterdir()} == set(ALIASES),
            "Expected only validation image directories")
    for alias in ALIASES:
        folder = images / alias
        names = {f"{i:05d}.png" for w, i in expected if w[0] == alias}
        require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == names,
                "Unexpected validation images")
    frames = []
    for (w, i), labels in sorted(groups.items()):
        path = images / w[0] / f"{i:05d}.png"
        require(not path.is_symlink() and path.is_file(), "Expected a regular image")
        require(all(r["status"] in ("enemy", "unclear") or
                    (len(labels) == 1 and r["status"] == "empty") for r in labels), "Invalid annotations")
        truth, unclear = ([box(r) for r in labels if r["status"] == kind] for kind in ("enemy", "unclear"))
        require(len(set(truth + unclear)) == len(truth + unclear), "Duplicate annotations")
        frames.append((w, i, path, truth, unclear))
    return frames


def projected_box(row):
    # A low-confidence prediction can fall entirely inside the letterbox padding.
    # Keep the raw coordinates, but give it zero area and thus zero IoU for scoring.
    x, y, u, v = (row[k] for k in ("x1", "y1", "x2", "y2"))
    return (x, y, u, v) if x < u and y < v else (0, 0, 0, 0)


def score(truth, unclear, proposals, threshold):
    """Apply the v24 maximum one-to-one assignment separately at each cutoff."""
    selected = [r for r in proposals if r["score"] >= threshold]
    pairs = match(truth, [projected_box(r) for r in selected])
    used = {j for _, j, _ in pairs}
    missed = [dict(r, threshold=threshold) for j, r in enumerate(selected) if j not in used]
    small = {i for i, b in enumerate(truth) if b[3] - b[1] < 75}
    counts = dict(enemies=len(truth), under75=len(small), boxes=len(selected),
                  hits=len(pairs), small_hits=sum(i in small for i, _, _ in pairs),
                  unmatched=len(missed), near_unclear=sum(r["unclear_iou"] >= .5 for r in missed),
                  touch_unclear=sum(r["unclear_iou"] > 0 for r in missed),
                  empty_fp=len(missed) if not truth and not unclear else 0)
    return counts, missed


def proposals(identity, detections, truth, unclear):
    for index, d in enumerate(detections):
        x, y, u, v = d.box
        row = dict(identity, index=index, x1=x, y1=y, x2=u, y2=v, score=d.score)
        region = projected_box(row)
        yield dict(row, best_iou=max((overlap(region, b) for b in truth), default=0.),
                   unclear_iou=max((overlap(region, b) for b in unclear), default=0.))


def summarize(rows, model, threshold, alias):
    subset = [r for r in rows if r["model"] == model and r["threshold"] == threshold
              and alias in ("all", r["alias"])]
    n = {k: sum(r[k] for r in subset) for k in COUNTS}
    return dict(model=model, threshold=threshold, alias=alias, frames=len(subset), **n,
                recall=n["hits"]/n["enemies"] if n["enemies"] else "",
                precision=n["hits"]/n["boxes"] if n["boxes"] else "",
                small_recall=n["small_hits"]/n["under75"] if n["under75"] else "",
                fp_per_frame=n["unmatched"]/len(subset))


def verify_previous(previous, weights, inputs, images, frames):
    """Verify the exact v29 pair and all fixed validation inputs before inference."""
    folder = previous / "evaluation"
    old = json.loads((folder / "provenance.json").read_text())
    require(old["models"] == dict(baseline=weights["baseline"], candidate=weights["v29"]),
            "Previous model mismatch")
    require(old["inputs"] == inputs and old["thresholds"] == list(THRESHOLDS)
            and old["iou"] == .5, "Previous validation protocol mismatch")
    expected = {path.relative_to(images).as_posix(): digest(path) for _, _, path, _, _ in frames}
    require(expected == old["images"], "Previous validation images mismatch")
    return expected


def verify_scores(previous, scores):
    """Replay both existing detectors and check every frame at every cutoff."""
    def key(row):
        return row["model"], row["window"], row["frame"], row["threshold"]

    expected = unique(read(previous / "evaluation" / "frames.csv"), key)
    for row in scores:
        if row["model"] == "candidate":
            continue
        actual = {field: str(value) for field, value in row.items()}
        if row["model"] == "v29":
            actual["model"] = "candidate"
        require(expected.pop(key(actual), None) == actual,
                f"Previous frame results not reproduced: {key(actual)}")
    require(not expected, "Unexpected previous frame results")


def evaluate(inventory, images, baseline, candidate, out, previous=None):
    require(not out.exists() and not out.is_symlink(), "Use a new output directory")
    plan = json.loads((inventory / "plan.json").read_text())
    frames = schedule(inventory, images, plan)
    paths = {"baseline": baseline}
    if previous is not None:
        paths["v29"] = previous / "training" / "candidate.onnx"
    paths["candidate"] = candidate
    weights = {name: digest(path) for name, path in paths.items()}
    require(weights["baseline"] == plan["weights"]["640"], "Unexpected v24 baseline")
    require(len(set(weights.values())) == len(weights), "Identical model files")
    inputs = {f: digest(inventory / f) for f in ("plan.json", "windows.csv", "manifest.csv", "truth.csv")}
    if previous is not None:
        expected = verify_previous(previous, weights, inputs, images, frames)
    detectors = {name: OnnxEnemy.load(path, proposals=True) for name, path in paths.items()}
    raw, scores, unmatched = [], [], []
    hashes = {}
    for w, i, path, truth, unclear in frames:
        payload = path.read_bytes()
        require(payload.startswith(b"\x89PNG\r\n\x1a\n"), "Expected a PNG")
        filename = path.relative_to(images).as_posix()
        hashes[filename] = sha256(payload).hexdigest()
        if previous is not None:
            require(hashes[filename] == expected[filename], "Validation frame changed")
        image = cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_COLOR)
        require(image is not None and image.shape == (1080, 1920, 3), "Expected a 1080p frame")
        for name, detector in detectors.items():
            identity = dict(model=name, alias=w[0], window=w, frame=i)
            rows = list(proposals(identity, detector(image), truth, unclear))
            raw.extend(rows)
            for threshold in THRESHOLDS:
                counts, misses = score(truth, unclear, rows, threshold)
                scores.append(dict(identity, threshold=threshold, **counts))
                unmatched.extend(misses)
    if previous is not None:
        verify_scores(previous, scores)
    totals = [summarize(scores, m, t, a) for t in THRESHOLDS
              for a in (*ALIASES, "all") for m in detectors]
    provenance = dict(models=weights, inputs=inputs, images=hashes, thresholds=THRESHOLDS, iou=.5)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("raw", raw), ("unmatched", unmatched), ("frames", scores), ("totals", totals)):
        write(out / (name + ".csv"), rows)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("inventory", "images", "baseline", "candidate", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--previous", type=Path, help="v29 experiment directory for a three-model replay")
    reports = evaluate(**vars(cli.parse_args()))
    for row in reports:
        if row["alias"] == "all":
            print(json.dumps(row))
