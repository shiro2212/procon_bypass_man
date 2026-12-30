"""Benchmark v33 and v34 offline. Stop on any prediction or evidence mismatch."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cv2 as cv
import numpy as np
import onnxruntime as rt

import enemy_zoom
import enemy_zoom_fast as fast
import enemy_zoom_overlap as overlap
from enemy_io import OnnxEnemy
from enemy_pair import ALIASES, THRESHOLDS, proposals, schedule, score, summarize
from enemy_pseudo import digest, load
from enemy_validation import box, read, require, unique, validate_split, write
from enemy_zoom_score import checked_inputs

MODELS = ("v33", "v34")
ADDED = ("F", "G", "H", "I")
# Lock the pre-inference assignment and the 16 windows, without storing private paths.
SPLIT = {"plan.json": "32a698019dbc3b580d6a43afbda453ea1b77be68abe259942a818ef1983a5979",
         "manifest.csv": "88a1dd9fc1133177160a9e444240bd0d57e6f6ee9ffba30868b17a6384a4a11d",
         "windows.csv": "c624526aa1b47b9f7905fe5e3cf50e8b28009b0ce4e57813e1210d72c389a984"}


def extension_frames(directory, inventory):
    """Read only the four allowlisted PNG sets. Never open a recording here."""
    require(all(digest(directory / name) == h for name, h in SPLIT.items()), "Changed v34 split")
    plan = load(directory / "plan.json")
    require(plan["previous_manifest"] == digest(inventory / "manifest.csv")
            and plan["reserved"] == load(inventory / "plan.json")["reserved"], "Changed holdouts")
    windows = unique(read(directory / "windows.csv"), lambda r: r["window"])
    validate_split(read(directory / "manifest.csv"), windows)
    labels = defaultdict(list)
    for r in read(directory / "truth.csv"):
        labels[r["window"], int(r["frame"])].append(r)
    images = directory / "validation"
    require(not images.is_symlink() and {p.name for p in images.iterdir()} == set(ADDED),
            "Unexpected validation directories")
    frames, hashes = [], {}
    for alias in ADDED:
        folder = images / alias
        schedule_rows = read(directory / (alias + ".csv"))
        targets = [(w, int(r["start"]) + 30 + 120*j)
                   for w, r in windows.items() if w[0] == alias for j in range(8)]
        require([(r["window"], int(r["frame"])) for r in schedule_rows] == targets
                and len(targets) == 32 and not folder.is_symlink()
                and {p.name for p in folder.iterdir()} == {f"{i:05}.png" for w, i in targets},
                "Unexpected v34 frames")
        for (w, i), meta in zip(targets, schedule_rows):
            group = labels.pop((w, i), [])
            require(group and all(r["status"] in ("enemy", "unclear") or
                                  (len(group) == 1 and r["status"] == "empty") for r in group),
                    "Missing or invalid labels")
            truth, unclear = ([box(r) for r in group if r["status"] == s] for s in ("enemy", "unclear"))
            require(len(set(truth + unclear)) == len(truth + unclear), "Repeated label")
            path = folder / f"{i:05}.png"
            require(path.is_file() and not path.is_symlink() and digest(path) == meta["sha256"],
                    "Invalid extension frame")
            hashes[path.relative_to(images).as_posix()] = meta["sha256"]
            frames.append((w, i, path, truth, unclear))
    require(not labels, "Off-schedule annotations")
    return frames, hashes


class Capture:
    """Retain the raw arrays until the timer stops. Never feed them back to inference."""

    def __init__(self, detector):
        self.session = detector.session
        self.outputs = []
        detector.session = self

    def run(self, *args):
        result = self.session.run(*args)
        self.outputs.append(result[0])
        return result

    def collect(self):
        # Concurrent crop calls may finish out of order. Preserve multiplicity.
        outputs, self.outputs = self.outputs, []
        return sorted(x.tobytes() for x in outputs)


def serial(full, zoom, image):
    original = full(image)
    found, audit = zoom(image, original)
    audit.pop("extra_ms")
    return original, found, audit


def compare(image, methods, reverse):
    expected, rows = None, []
    order = MODELS[::-1] if reverse else MODELS
    for repeat, pair in enumerate((order, order[::-1]), 1):
        for position, name in enumerate(pair, 1):
            method, whole, crops = methods[name]
            start = perf_counter_ns()
            original, found, evidence = method(image)
            elapsed = perf_counter_ns() - start
            a, b = whole.collect(), crops.collect()
            require(len(a) == 1 and 40 <= len(b) <= 100, "Incomplete inference")
            payload = json.dumps([[*d.box, d.score] for d in found], separators=(",", ":"),
                                 allow_nan=False).encode()
            actual = original, payload, evidence, a, b
            if expected is None:
                expected = actual
            require(actual == expected, "Raw ONNX outputs, detections or decision evidence differ")
            rows.append(dict(model=name, repeat=repeat, position=position, total_ms=elapsed/1e6,
                             crops=len(b), boxes=len(found), sha256=sha256(payload).hexdigest(),
                             tensor_sha256=sha256(b"".join(a + b)).hexdigest()))
    return found, rows


def replay(frames, hashes, methods, aliases):
    timings, raw, scores, missed = [], [], [], []
    for n, (window, i, path, truth, unclear) in enumerate(frames):
        payload = path.read_bytes()
        require(sha256(payload).hexdigest() == hashes[f"{window[0]}/{path.name}"], "PNG changed")
        image = cv.imdecode(np.frombuffer(payload, np.uint8), cv.IMREAD_COLOR)
        require(image is not None and image.shape == (1080, 1920, 3), "Expected full HD")
        if not n:
            compare(image, methods, False)
        found, samples = compare(image, methods, bool(n % 2))
        identity = dict(alias=window[0], window=window, frame=i)
        timings.extend(dict(identity, **r) for r in samples)
        # Identical outputs are scored once, independently of timing and execution order.
        items = list(proposals(identity, found, truth, unclear))
        raw.extend(items)
        for t in THRESHOLDS:
            counts, errors = score(truth, unclear, items, t)
            scores.append(dict(model="both", **identity, threshold=t, **counts))
            missed.extend(errors)
        if (n+1) % 8 == 0:
            print("Matched", n+1, "of", len(frames), flush=True)
    totals = [summarize(scores, "both", t, a) for t in THRESHOLDS for a in (*aliases, "all")]
    speed = []
    for a in (*aliases, "all"):
        values = [[r["total_ms"] for r in timings if r["model"] == model and a in ("all", r["alias"])]
                  for model in MODELS]
        for label, func in (("median", median), ("mean", mean), ("p95", lambda v: np.percentile(v, 95))):
            old, new = map(func, values)
            speed.append(dict(alias=a, statistic=label, trials=len(values[0]), v33_ms=old, v34_ms=new,
                              reduction_pct=100*(1-new/old)))
    return dict(raw=raw, frames=scores, unmatched=missed, totals=totals, timings=timings, speed=speed)


def verify_previous(previous, tables):
    for name in ("raw", "frames", "unmatched", "totals"):
        old = [r for r in read(previous / "evaluation" / (name+".csv")) if r["model"] == "candidate"]
        actual = [dict({k: str(v) for k, v in r.items()}, model="candidate") for r in tables[name]]
        require(old == actual, f"v33 {name} changed")


def benchmark(inventory, v31, v33, crop_weights, out, extension=None):
    require(not out.exists() and not out.is_symlink(), "Choose a fresh output directory")
    cv.setNumThreads(1)
    model, _, source = checked_inputs(inventory, v31)
    old = load(v33 / "evaluation/provenance.json")
    require(old["inputs"] == source["inputs"] and old["images"] == source["images"]
            and old["fast"] == dict(workers=fast.WORKERS, threads=1, source=digest(Path(fast.__file__)))
            and old["zoom"]["source"] == digest(Path(enemy_zoom.__file__))
            and old["zoom"]["crop"] == digest(crop_weights) == overlap.CROP_SHA
            and old["models"]["candidate"] == digest(model) and old["iou"] == .5
            and old["thresholds"] == list(THRESHOLDS), "Unexpected v33 configuration")
    if extension is None:
        aliases, hashes = ALIASES, old["images"]
        frames = schedule(inventory, v33 / "validation", load(inventory / "plan.json"))
        inputs = source["inputs"]
    else:
        aliases = ADDED
        frames, hashes = extension_frames(extension, inventory)
        inputs = {p: digest(extension / p) for p in (*SPLIT, "truth.csv", *(a+".csv" for a in ADDED))}
    original = OnnxEnemy.load(model, proposals=True)
    current = overlap.full_model(model, old["models"]["candidate"])
    crop = fast.crop_model(crop_weights, overlap.CROP_SHA)
    optimized, count = overlap.compact_crop(crop_weights, overlap.CROP_SHA)
    report = dict(inputs=inputs, images=hashes, thresholds=THRESHOLDS, iou=.5,
                  weights=dict(full=digest(model), crop=digest(crop_weights)),
                  source={p.name: digest(p) for p in map(Path, [fast.__file__, overlap.__file__, __file__])},
                  onnxruntime=rt.__version__, opencv=cv.__version__, removed_reorders=count,
                  order="ABBA / BAAB alternating; warmup ABBA excluded", workers=fast.WORKERS)
    with fast.FastZoom(crop) as base, overlap.OverlapZoom(optimized) as new:
        methods = {"v33": (lambda im: serial(original, base, im), Capture(original), Capture(crop)),
                   "v34": (lambda im: new(im, current), Capture(current), Capture(optimized))}
        result = replay(frames, hashes, methods, aliases)
    if extension is None:
        verify_previous(v33, result)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as name:
        work = Path(name)
        for key, rows in result.items():
            write(work / (key+".csv"), rows)
        (work / "provenance.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        work.rename(out)
    print(result["speed"][-3:])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("inventory", "v31", "v33", "crop-weights", "out", "extension"):
        cli.add_argument("--"+option, type=Path, required=option != "extension")
    benchmark(**vars(cli.parse_args()))
