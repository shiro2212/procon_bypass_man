"""Find small enemy pseudo-labels by replaying short, training-only D4 tracks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv

from enemy_context import extract, prepare, verify_strip
from enemy_finetune import BATCH, LR, SEED, WIDTHS, export, graph, save_json, train_head
from enemy_negative import empty_pool
from enemy_pseudo import digest, eligible, load, teacher
from enemy_review import rectangle, require, yolo
from enemy_small_track import corroborated, diversify, investigate, nearby

OFFSETS = tuple(range(-11, 12))
EPOCHS = 3


def seeds(batch, inventory, first, second, videos, scan):
    """Re-use the v25 scan as search hints only. Never revive held or empty images."""
    approved = eligible(batch, inventory, first, second)
    ignored = set((batch / "skip.txt").read_text().splitlines())
    work = prepare(batch, inventory, videos)
    for video, known in work:
        name = video.stem
        directory = scan / name
        cache = directory / "candidates.json"
        require(not directory.is_symlink() and not cache.is_symlink(), "Linked scan")
        data = load(cache)
        require((data["recording"], data["bytes"], data["step"]) ==
                (name, video.stat().st_size, 24), "Different training scan")
        rows = {}
        for k, item in enumerate(data["frames"]):
            index = item["frame"]
            require(type(index) is int and index % 24 == 0 and 0 <= index < 1000000
                    and (not k or index > data["frames"][k-1]["frame"])
                    and item["filename"] == f"{name}_{index:06d}.jpg", "Wrong scan frame")
            filename = item["filename"]
            if filename in ignored or index < 11:
                continue
            if index in known:
                if filename not in approved or len(approved[filename]["boxes"]) != 1:
                    continue
                box, = approved[filename]["boxes"]
                row = known[index]
            else:
                choices = [b for b in item["boxes"] if b["confidence"] >= .10
                           and not b["marker"] and not b["device"]
                           and b["enemy"] >= .12 and b["own"] < b["enemy"]
                           and 24 <= b["height"] < 100]
                if len(choices) != 1:
                    continue
                box = rectangle(choices[0]["box"])
                source = directory / filename
                require(not source.is_symlink(), "Linked scan image")
                row = dict(recording=name, filename=filename, frame=index, pts=item["pts"],
                           sha256=digest(source), task_frame=k)
            if 24 <= box[3]-box[1] < 100 and box[2]-box[0] >= 16:
                rows[index] = dict(row, seed=list(box), agreed=index in known)
        if rows:
            yield video, rows


def decode(batch, inventory, first, second, videos, scan, work):
    """Check the source frames against v25. Store actual presentation times for both directions."""
    sources = list(seeds(batch, inventory, first, second, videos, scan))
    require(sources, "No training sources")
    work.mkdir(parents=True, exist_ok=False)
    frames = work / "frames"
    frames.mkdir()
    records = []
    for video, rows in sources:
        print("Decoding training anchors:", video.stem, len(rows), flush=True)
        for record, row in zip(extract(video, rows, frames, offsets=OFFSETS), rows.values(), strict=True):
            records.append(dict(record, seed=row["seed"], agreed=row["agreed"]))
    save_json(work / "index.json", records)


def inherited(batch, inventory, first, second, v30, checkpoint, weights, crop_weights):
    """Use v30's exact labels only after verifying their training roots and detector."""
    plan = load(v30 / "plan.json")
    require(digest(checkpoint) == plan["checkpoint"] and digest(weights) == plan["baseline"]
            and digest(crop_weights) == plan["crop"] and digest(v30 / "selected.json") == plan["selection"]
            and digest(v30 / "negatives.json") == plan["negative_selection"], "Changed v30 inputs")
    positives = load(v30 / "selected.json")
    negatives = load(v30 / "negatives.json")
    known = eligible(batch, inventory, first, second)
    empty = {r["filename"]: r for r in empty_pool(batch, inventory, first, second)}
    require(len(positives) == 6 and len(negatives) == 12
            and len({r["sha256"] for r in positives + negatives}) == 18, "Expected v30 selection")
    for r in positives:
        row = known.get(r["filename"])
        require(row and row["sha256"] == r["sha256"] and [list(b) for b in row["boxes"]] == r["boxes"]
                and len(r["boxes"]) == 1 and r["boxes"][0][3]-r["boxes"][0][1] < 75,
                "Changed v30 positive")
    for r in negatives:
        row = empty.get(r["filename"])
        require(row and row["sha256"] == r["sha256"] and r["boxes"] == [] and r["hits"],
                "Changed v30 negative")
    return positives, negatives


def observe(row, frames, full, patch):
    center = investigate(row, frames, 11, full, patch)
    return [center, *nearby(row, frames, center, full, patch)]


def collect(sources, work, full, patch, old, batch):
    frames = work / "frames"
    require(not frames.is_symlink(), "Linked frame directory")
    index = load(work / "index.json")
    rows = [row for _, targets in sources for row in targets.values()]
    require(len(rows) == len(index) > 0, "Incomplete training windows")
    for row, record in zip(rows, index):
        verify_strip(record, row, frames, offsets=OFFSETS)
        require(record["seed"] == row["seed"] and record["agreed"] == row["agreed"]
                and record["filename"] == row["filename"] and record["sha256"] == row["sha256"],
                "Stale search hints")
    audit, pool = [], []
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = workers.map(lambda row: observe(row, frames, full, patch), rows)
        for record, tracks in zip(index, results):
            for track in tracks:
                require(track["anchor"] == record["filename"], "Mixed training windows")
                pool.extend(corroborated(track, record["strip"]))
            audit.append(dict(record, tracks=tracks))
            if len(audit) % 20 == 0:
                print("Windows and candidates:", len(audit), len(pool), flush=True)
    additions = diversify(pool, old, frames, batch, limit=30)
    require(len(additions) >= 6, "Not enough distinct small enemies for this run")
    return audit, pool, additions


def stage(out, batch, frames, positives, negatives, additions):
    labels = out / "labels"
    labels.mkdir()
    for source, rows in ((batch / "images", positives + negatives), (frames, additions)):
        for r in rows:
            name = r["filename"]
            group = name.split("_")[0]
            src = (source if source == frames else source / group) / name
            target = out / "images" / group / name
            require(not src.is_symlink() and digest(src) == r["sha256"] and not target.exists(),
                    "Changed or duplicate training image")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(src.read_bytes())
            label = labels / target.with_suffix(".txt").name
            label.write_text("".join(yolo(b) for b in r["boxes"]), encoding="ascii")
    save_json(out / "selected.json", positives + additions)
    save_json(out / "negatives.json", negatives)


def run(batch, inventory, first, second, videos, scan, work, weights, crop_weights,
        v30, checkpoint, out):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    import ultralytics

    require(not out.exists() and not out.is_symlink(), "Choose a new experiment")
    require(checkpoint.is_file() and checkpoint.suffix == ".pt", "Use a local checkpoint")
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    positives, negatives = inherited(batch, inventory, first, second, v30, checkpoint, weights, crop_weights)
    frozen = load(inventory / "plan.json")
    full, patch = teacher(weights, 640, frozen), teacher(crop_weights, 320, frozen)
    sources = list(seeds(batch, inventory, first, second, videos, scan))
    audit, pool, additions = collect(sources, work, full, patch, positives + negatives, batch)
    selected = positives + additions
    print("Positive images, added, negative images:", len(selected), len(additions), len(negatives),
          flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        temp = Path(folder)
        copy = temp / "source.pt"
        copy.write_bytes(checkpoint.read_bytes())
        base = load(v30 / "plan.json")
        require(digest(copy) == base["checkpoint"] and graph(export(copy)) == graph(weights),
                "Checkpoint differs from v30 starting model")
        target = temp / "run"
        target.mkdir()
        stage(target, batch, work / "frames", positives, negatives, additions)
        save_json(target / "audit.json", audit)
        save_json(target / "pool.json", pool)
        plan = dict(seed=SEED, epochs=EPOCHS, widths=WIDTHS[:EPOCHS], max_batch=BATCH*2, imgsz=640,
                    optimizer="AdamW", lr=LR, weight_decay=.0005, train="head only, BN frozen",
                    torch=torch.__version__, ultralytics=ultralytics.__version__,
                    checkpoint=base["checkpoint"], baseline=base["baseline"], crop=base["crop"],
                    inherited=base["selection"], selection=digest(target / "selected.json"),
                    negative_selection=digest(target / "negatives.json"), negatives_per_epoch=len(negatives))
        require(plan["negative_selection"] == base["negative_selection"], "Changed v30 negatives")
        save_json(target / "plan.json", plan)
        result = train_head(copy, target, selected, target, negatives, epochs=EPOCHS,
                            negatives_per_epoch=len(negatives))
        pt = target / "candidate.pt"
        candidate = export(pt)
        require(graph(candidate) != graph(weights) and digest(checkpoint) == plan["checkpoint"]
                and digest(weights) == plan["baseline"] and digest(crop_weights) == plan["crop"],
                "Check model identities")
        result.update(candidate=digest(candidate), pt=digest(pt), windows=len(audit),
                      corroborated=len(pool), additions=len(additions), boxes=len(selected),
                      positives=len(selected), negatives=len(negatives), images=len(selected)+len(negatives))
        save_json(target / "result.json", result)
        target.rename(out)
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("batch", "inventory", "first", "second", "scan", "work"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--video", dest="videos", type=Path, action="append", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("decode")
    train = commands.add_parser("train")
    for flag in ("weights", "crop-weights", "checkpoint", "v30", "out"):
        train.add_argument("--" + flag, type=Path, required=True)
    return parser


if __name__ == "__main__":
    args = vars(arguments().parse_args())
    if args.pop("action") == "decode":
        decode(**args)
    else:
        print(run(**args))
