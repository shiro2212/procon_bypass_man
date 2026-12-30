"""Compare v31 with zoom inference on exactly the same offline PNG frames."""
from hashlib import sha256
import json
from math import isfinite
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2 as cv
import numpy as np

from enemy_io import OnnxEnemy
from enemy_pair import ALIASES, THRESHOLDS, digest, proposals, schedule, score, summarize
from enemy_validation import read, require, unique, write

MODELS = ("v31", "candidate")


def checked_inputs(inventory, previous):
    """Verify the schedule, scoring inputs, checkpoint and every PNG before inference."""
    images = previous / "validation"
    model = previous / "training" / "candidate.onnx"
    old = json.loads((previous / "evaluation" / "provenance.json").read_text())
    result = json.loads((previous / "training" / "result.json").read_text())
    plan = json.loads((inventory / "plan.json").read_text())
    frames = schedule(inventory, images, plan)
    require(set(old["models"]) == {"baseline", "v29", "v30", "candidate"}
            and old["models"]["baseline"] == plan["weights"]["640"]
            and not model.is_symlink() and digest(model) == result["candidate"] == old["models"]["candidate"],
            "Unexpected v31 model")
    inputs = {f: digest(inventory / f) for f in ("plan.json", "windows.csv", "manifest.csv", "truth.csv")}
    require(inputs == old["inputs"] and old["thresholds"] == list(THRESHOLDS) and old["iou"] == .5,
            "Changed validation protocol")
    hashes = {path.relative_to(images).as_posix(): digest(path) for _, _, path, _, _ in frames}
    require(len(hashes) == 96 and hashes == old["images"], "Changed validation images")
    return model, frames, dict(models=dict.fromkeys(MODELS, result["candidate"]), inputs=inputs,
                               images=hashes, thresholds=THRESHOLDS, iou=.5)


def verify_v31(previous, scores, totals):
    """The v31 report named the current baseline 'candidate'. Compare every field."""
    for name, rows, fields, count in (("frames", scores, ("window", "frame", "threshold"), 288),
                                      ("totals", totals, ("alias", "threshold"), 12)):
        def key(row):
            return tuple(row[k] for k in fields)

        old = read(previous / "evaluation" / (name + ".csv"))
        expected = unique((row for row in old if row["model"] == "candidate"), key)
        require(len(expected) == count, f"Incomplete v31 {name}")
        for row in rows:
            if row["model"] == "v31":
                actual = {k: str(v) for k, v in row.items()}
                actual["model"] = "candidate"
                require(expected.pop(key(actual), None) == actual,
                        f"v31 {name} not reproduced: {key(actual)}")
        require(not expected, f"Missing v31 {name} scores")


def evaluate(inventory, previous, out, zoom, *, settings=None):
    """Run the full-screen model once. The zoom function receives no labels or frame IDs."""
    require(not out.exists() and not out.is_symlink(), "Choose a new output directory")
    model, frames, provenance = checked_inputs(inventory, previous)
    provenance["zoom"] = settings if settings is not None else {}
    detector = OnnxEnemy.load(model, proposals=True)
    raw, scores, unmatched, audit = [], [], [], []
    for window, index, path, truth, unclear in frames:
        name = path.relative_to(previous / "validation").as_posix()
        payload = path.read_bytes()
        require(payload.startswith(b"\x89PNG\r\n\x1a\n")
                and sha256(payload).hexdigest() == provenance["images"][name], "Changed validation PNG")
        image = cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_COLOR)
        require(image is not None and image.shape == (1080, 1920, 3), "Expected a 1080p frame")
        original = detector(image)
        augmented, detail = zoom(image, list(original))
        require(isinstance(detail, dict), "Expected zoom evidence")
        audit.append(dict(alias=window[0], window=window, frame=index, image=name, audit=detail))
        for label, detections in zip(MODELS, (original, augmented)):
            identity = dict(model=label, alias=window[0], window=window, frame=index)
            rows = list(proposals(identity, detections, truth, unclear))
            require(all(0 <= row["score"] <= 1 and all(isfinite(row[k]) for k in ("x1", "y1", "x2", "y2"))
                        for row in rows), "Invalid zoom prediction")
            raw.extend(rows)
            for threshold in THRESHOLDS:
                counts, misses = score(truth, unclear, rows, threshold)
                scores.append(dict(identity, threshold=threshold, **counts))
                unmatched.extend(misses)
    totals = [summarize(scores, m, t, a) for t in THRESHOLDS for a in (*ALIASES, "all") for m in MODELS]
    verify_v31(previous, scores, totals)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        work = Path(folder)
        for name, rows in (("raw", raw), ("unmatched", unmatched), ("frames", scores), ("totals", totals)):
            write(work / (name + ".csv"), rows)
        for name, data in (("provenance", provenance), ("audit", audit)):
            (work / (name + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")
        work.rename(out)
    return totals
