"""Paired v32/v33 timings on the original 96 offline frames, without changing the models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cv2 as cv
import numpy as np
import onnxruntime as rt

import enemy_zoom as reference
import enemy_zoom_fast as fast
from enemy_io import OnnxEnemy
from enemy_pair import ALIASES, THRESHOLDS, proposals, schedule, score, summarize
from enemy_pseudo import digest, load, teacher
from enemy_validation import read, require, write
from enemy_zoom_score import checked_inputs

MODELS = ("v32", "candidate")


def prepare(inventory, v31, v32, crop_weights):
    model, _, source = checked_inputs(inventory, v31)
    report = load(v32 / "evaluation/provenance.json")
    source["thresholds"] = list(source["thresholds"])
    for field in ("images", "inputs", "iou", "thresholds"):
        require(source[field] == report[field], f"Changed {field}")
    require(report["models"] == dict.fromkeys(("v31", "candidate"), digest(model)),
            "Different full-screen model")
    plan = load(inventory / "plan.json")
    zoom = report["zoom"]
    require(digest(crop_weights) == zoom["crop"] == plan["weights"]["320"]
            and digest(Path(reference.__file__)) == zoom["source"]
            and [list(tile) for tile in reference.tiles()] == zoom["tiles"]
            and list(fast.WIDTHS) == zoom["centered_widths"] and zoom["mirrored"] is True
            and zoom["seed_limit"] == 6, "Different v32 zoom configuration")
    images = v32 / "validation"
    frames = schedule(inventory, images, plan)
    require({p.relative_to(images).as_posix(): digest(p) for _, _, p, _, _ in frames}
            == report["images"], "Different v32 frames")
    report.update(models=dict.fromkeys(MODELS, digest(model)),
                  fast=dict(workers=fast.WORKERS, threads=1, source=digest(Path(fast.__file__))),
                  benchmark=dict(onnxruntime=rt.__version__, opencv=cv.__version__, repeats=2,
                                 clock="perf_counter_ns", warmup="one untimed ABBA on first image"))
    return model, plan, frames, report


def compare(image, full, methods, reverse=False):
    """Two pairs per image. Alternate which model goes first, reversing for pair two."""
    results, rows = {}, []
    expected = None
    order = MODELS[::-1] if reverse else MODELS
    for repeat, pair in enumerate((order, order[::-1]), 1):
        for position, name in enumerate(pair, 1):
            method = methods[name]
            start = perf_counter_ns()
            original = full(image)
            split = perf_counter_ns()
            found, audit = method(image, original)
            end = perf_counter_ns()
            # Check every intermediate group and the final ordered output, outside timing.
            detail = {k: v for k, v in audit.items() if k != "extra_ms"}
            actual = original, found, detail
            if expected is None:
                expected = actual
            require(actual == expected, "v32 and v33 disagree on predictions or evidence")
            payload = json.dumps([[*d.box, d.score] for d in found], separators=(",", ":"),
                                 allow_nan=False).encode()
            rows.append(dict(model=name, repeat=repeat, position=position,
                             full_ms=(split-start)/1e6, zoom_ms=(end-split)/1e6,
                             total_ms=(end-start)/1e6, boxes=len(found),
                             sha256=sha256(payload).hexdigest()))
            results[name] = found
    return results, rows


def check_previous(v32, name, rows):
    """Match every v32 CSV field in both versions, including unrounded boxes."""
    expected = [r for r in read(v32 / "evaluation" / (name + ".csv")) if r["model"] == "candidate"]
    for model in MODELS:
        actual = [dict({k: str(v) for k, v in r.items()}, model="candidate")
                  for r in rows if r["model"] == model]
        require(expected == actual, f"v32 {name} not reproduced by {model}")


def replay(frames, images, hashes, full, methods):
    clock, raw, scores, unmatched = [], [], [], []
    for number, (w, i, path, truth, unclear) in enumerate(frames):
        payload = path.read_bytes()
        require(sha256(payload).hexdigest() == hashes[path.relative_to(images).as_posix()],
                "Validation frame changed during replay")
        image = cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_COLOR)
        require(image is not None and image.shape == (1080, 1920, 3), "Invalid PNG")
        if number == 0:
            compare(image, full, methods)
        detections, samples = compare(image, full, methods, reverse=bool(number % 2))
        identity = dict(alias=w[0], window=w, frame=i)
        clock.extend(dict(identity, **sample) for sample in samples)
        for model in MODELS:
            key = dict(model=model, **identity)
            items = list(proposals(key, detections[model], truth, unclear))
            raw.extend(items)
            for threshold in THRESHOLDS:
                counts, missed = score(truth, unclear, items, threshold)
                scores.append(dict(key, threshold=threshold, **counts))
                unmatched.extend(missed)
        if (number+1) % 8 == 0:
            print("Matched", number+1, "of", len(frames), flush=True)
    totals = [summarize(scores, m, t, a) for t in THRESHOLDS for a in (*ALIASES, "all") for m in MODELS]
    return dict(raw=raw, frames=scores, unmatched=unmatched, totals=totals), clock


def benchmark(inventory, v31, v32, crop_weights, out):
    require(not out.exists() and not out.is_symlink(), "Choose a fresh output folder")
    cv.setNumThreads(1)
    model, plan, frames, report = prepare(inventory, v31, v32, crop_weights)
    full = OnnxEnemy.load(model, proposals=True)
    old = reference.Zoom(teacher(crop_weights, 320, plan))
    with fast.FastZoom(fast.crop_model(crop_weights, report["zoom"]["crop"])) as new:
        tables, timings = replay(frames, v32 / "validation", report["images"], full,
                                 {"v32": old, "candidate": new})
    for name, rows in tables.items():
        check_previous(v32, name, rows)
    require(len(timings) == 384, "Incomplete benchmark")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        for name, rows in tables.items():
            write(work / (name + ".csv"), rows)
        write(work / "timings.csv", timings)
        (work / "provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        work.rename(out)
    for model in MODELS:
        for key in ("full_ms", "zoom_ms", "total_ms"):
            values = [r[key] for r in timings if r["model"] == model]
            print(model, key, dict(mean=mean(values), median=median(values),
                                   p95=float(np.percentile(values, 95))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("inventory", "v31", "v32", "crop-weights", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    benchmark(**vars(cli.parse_args()))
