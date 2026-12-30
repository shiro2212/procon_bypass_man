"""Trace v34 without changing its inputs, models, tiling or acceptance rules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2 as cv
import numpy as np

import enemy_zoom as zoom
import enemy_zoom_fast as fast
import enemy_zoom_overlap as cpu
import enemy_zoom_parity as parity
from enemy_io import OnnxEnemy
from enemy_pair import THRESHOLDS, digest, proposals, schedule, score
from enemy_pseudo import load
from enemy_validation import read, require, unique, write
from enemy_weak import _teams

# Fixed v34 reports pin every PNG, label file and expected full/crop output digest.
FROZEN = {
    "original": ("16e14178751f76144ef63af886001dfb7e56ce8c87920707c0e355b587a09efe",
                 "f34cc3cd9d57adab5ae01e4471a569c0c421592e3540ad1e8f5cd80f816361dc"),
    "added": ("1072ff197a3c4bb5174139ac8c1aec414ca2dbf7168a220a1de40115bd7e7831",
              "103b558231a09d8ec109370c88649551cb41a8d41816212dba81f6f013516109"),
}


def inputs(inventory, v34, full_weights, crop_weights):
    frames = []
    weights = dict(full=digest(full_weights), crop=digest(crop_weights))
    for subset, (report_sha, timing_sha) in FROZEN.items():
        folder = v34 / subset
        require(digest(folder / "provenance.json") == report_sha
                and digest(folder / "timings.csv") == timing_sha, "Changed v34 report")
        report = load(folder / "provenance.json")
        labels = inventory if subset == "original" else v34 / "extension"
        require(report["weights"] == weights and report["iou"] == .5
                and report["thresholds"] == list(THRESHOLDS)
                and all(digest(labels / k) == h for k, h in report["inputs"].items())
                and all(digest(Path(__file__).with_name(k)) == h for k, h in report["source"].items()),
                "Changed labels, weights or v34 implementation")
        if subset == "original":
            batch = schedule(inventory, v34 / "validation", load(inventory / "plan.json"))
        else:
            batch, _ = parity.extension_frames(labels, inventory)
        timing = unique((r for r in read(folder / "timings.csv") if r["model"] == "v34"),
                        lambda r: (r["window"], int(r["frame"]), int(r["repeat"])))
        scores = unique(read(folder / "frames.csv"),
                        lambda r: (r["window"], int(r["frame"]), float(r["threshold"])))
        for window, index, path, truth, unclear in batch:
            hashes = [timing.pop((window, index, repeat)) for repeat in (1, 2)]
            require(all(hashes[0][k] == hashes[1][k] for k in ("sha256", "tensor_sha256", "crops")),
                    "Inconsistent baseline")
            expected = [scores.pop((window, index, t)) for t in THRESHOLDS]
            sha = report["images"][f"{window[0]}/{path.name}"]
            frames.append((path, sha, window, index, truth, unclear, hashes[0], expected))
        require(not timing and not scores, "Incomplete v34 set")
    require(len(frames) == 224 and sum(len(r[4]) for r in frames) == 80, "Unexpected sample")
    return frames


class Observed:
    """A per-job ONNX session facade, so a parallel result keeps its own tile and direction."""

    def __init__(self, session):
        self.session = session
        self.rows = []

    def run(self, *args):
        result = self.session.run(*args)
        self.rows.append(result[0][0])
        return result


def crop_job(image, crop, job, centered):
    session = Observed(crop.session)
    proxy = SimpleNamespace(session=session, name=crop.name)
    if centered:
        peak, tile = job
        views = fast.centered_pair(image, proxy, job)
    else:
        peak, tile = None, job
        views = fast.grid_pair(image, proxy, job)
    require(len(session.rows) == 2 or (centered and not session.rows), "Incomplete crop pair")
    calls = [dict(stage="center" if centered else "grid", tile=tile, flip=bool(n),
                  peak=peak.box if centered else None) for n in range(len(session.rows))]
    return views, calls, session.rows


def observe(image, full, crop, pool):
    # Same execution and voting order as OverlapZoom. Only the job metadata are new.
    pending = [pool.submit(crop_job, image, crop, t, False) for t in zoom.tiles()]
    session = Observed(full.session)
    original = OnnxEnemy(session.session, proposals=True)
    original.session = session
    base = original(image)
    calls, raw = [dict(stage="full")], list(session.rows)

    def collect(futures):
        result = []
        for future in futures:
            views, meta, arrays = future.result()
            result.extend(views)
            calls.extend(meta)
            raw.extend(arrays)
        return result

    grid = collect(pending)
    peaks = zoom.seeds(grid, base)
    extra = collect([pool.submit(crop_job, image, crop, job, True) for job in fast.centered_jobs(peaks)])
    found, audit = zoom.merge(image, base, grid + extra)
    info = dict(calls=calls, full=list(map(asdict, base)), grid=list(map(asdict, grid)),
                center=list(map(asdict, extra)), peaks=list(map(asdict, peaks)),
                teams=_teams(image), audit=audit, final=list(map(asdict, found)))
    return info, np.stack(raw), found


def validate(info, raw, target):
    require(len(raw) == len(info["calls"]) == int(target["crops"])+1, "Wrong number of crops")
    key = sha256(raw[0].tobytes() + b"".join(sorted(x.tobytes() for x in raw[1:]))).hexdigest()
    boxes = [[*d["box"], d["score"]] for d in info["final"]]
    payload = json.dumps(boxes, separators=(",", ":"), allow_nan=False).encode()
    require(key == target["tensor_sha256"] and sha256(payload).hexdigest() == target["sha256"],
            "v34 tensor or ordered detection mismatch")


def trace(inventory, v34, full_weights, crop_weights, out):
    require(not out.exists() and not out.is_symlink(), "Choose a new output directory")
    cv.setNumThreads(1)
    batch = inputs(inventory, v34, full_weights, crop_weights)
    full = cpu.full_model(full_weights, digest(full_weights))
    crop, _ = cpu.compact_crop(crop_weights, cpu.CROP_SHA)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, ThreadPoolExecutor(fast.WORKERS) as pool:
        dest, rows = Path(tmp), []
        for path, sha, w, i, truth, unclear, target, expected in batch:
            png = path.read_bytes()
            require(sha256(png).hexdigest() == sha, "Changed validation image")
            image = cv.imdecode(np.frombuffer(png, np.uint8), cv.IMREAD_COLOR)
            require(image is not None and image.shape == (1080, 1920, 3), "Invalid image")
            info, raw, found = observe(image, full, crop, pool)
            validate(info, raw, target)
            items = list(proposals({}, found, truth, unclear))
            for t, row in zip(THRESHOLDS, expected):
                counts, _ = score(truth, unclear, items, t)
                require(all(str(v) == row[k] for k, v in counts.items()), "Changed score")
            info.update(window=w, frame=i, truth=truth, unclear=unclear)
            filename = f"{w}-{i}.npz"
            np.savez(dest / filename, raw=raw, info=json.dumps(info, allow_nan=False))
            rows.append(dict(window=w, frame=i, file=filename, sha256=digest(dest / filename),
                             tensor_sha256=target["tensor_sha256"], final_sha256=target["sha256"],
                             crops=len(raw)-1, truth=len(truth), hits=expected[0]["hits"],
                             unmatched=expected[0]["unmatched"]))
            if len(rows) % 32 == 0:
                print("Verified", w[0], len(rows), "frames", flush=True)
        write(dest / "index.csv", rows)
        dest.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "v34", "full-weights", "crop-weights", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    trace(**vars(cli.parse_args()))
