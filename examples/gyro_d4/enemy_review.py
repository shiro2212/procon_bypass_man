"""Prepare a separate CVAT review project, then stage explicitly reviewed images."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import enemy_cvat_backup as backup


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_inputs(batch, inventory):
    """Require the selected v25 frames and reject all sources in the v24 ledger."""
    plan = json.loads((inventory / "plan.json").read_text())
    ledger = read_csv(inventory / "manifest.csv")
    blocked = {r["recording"] for r in ledger}
    protected = set()
    for role, paths in [("validation", plan["validation"].values()), ("reserved", plan["reserved"])]:
        names = {Path(s).stem for s in paths}
        require(len(names) == 3 and names == {r["recording"] for r in ledger if r["role"] == role},
                "Holdout inventory mismatch")
        protected.update(names)
    require(len(protected) == 6, "Expected six distinct holdouts")
    dates = {name[:8] for name in protected}
    folders = backup.inventory(batch / "images")
    for name, images in folders.items():
        require(re.fullmatch(r"[0-9]{8}-[0-9]{6}", name) and name not in blocked
                and name[:8] not in dates, "Not an eligible recording")
        require(all(re.fullmatch(name + r"_[0-9]{6}\.jpg", p.name) for p in images),
                "Wrong recording for image")
    manifest = batch / "manifest.csv"
    backup.check_selection(folders, manifest)
    rows = read_csv(manifest)
    require(len({r["sha256"] for r in rows}) == len(rows), "Repeated image")
    return folders, {r["filename"]: r for r in rows}


def rectangle(points):
    require(isinstance(points, list) and len(points) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in points),
            "Expected four finite coordinates")
    left, top, right, bottom = points
    require(0 <= left < right <= 1920 and 0 <= top < bottom <= 1080, "Bad rectangle")
    return left, top, right, bottom


def make_draft(batch, inventory, draft, destination, project):
    folders, by_name = check_inputs(batch, inventory)
    supplied = json.loads(draft.read_text(encoding="utf-8"))
    require(isinstance(supplied, list), "Expected one draft row per frame")
    frames = {r["filename"]: r for r in supplied}
    require(len(frames) == len(supplied) and frames.keys() == by_name.keys(),
            "Draft must cover every image exactly once")
    shapes = {}
    flagged = 0
    for name, images in folders.items():
        shapes[name] = []
        for frame, image in enumerate(images):
            row = frames[image.name]
            require(row["sha256"] == by_name[image.name]["sha256"], "Stale draft")
            require(type(row["hold"]) is bool and isinstance(row["uncertain"], list)
                    and isinstance(row["boxes"], list), "Missing review information")
            # Uncertain regions are review hints only. Never export them as training labels.
            for points in row["uncertain"]:
                rectangle(points)
            flagged += int(bool(row["uncertain"]) or row["hold"])
            boxes = [rectangle(p) for p in row["boxes"]]
            require(len(set(boxes)) == len(boxes), "Duplicate box")
            for box in boxes:
                shapes[name].append(dict(label="enemy", type="rectangle", frame=frame,
                                         points=list(box), source="auto", attributes=[],
                                         occluded=False, outside=False, rotation=0, z_order=0))
    report = backup.pack(project, batch / "images", destination,
                         manifest=batch / "manifest.csv", drafts=shapes)
    return dict(report, flagged_images=flagged)


def reviewed_boxes(archive, prefix, meta, filenames):
    """Read a completed one-job CVAT backup, retaining the job's actual frame order."""
    job, = meta["jobs"]
    require(job["type"] == "annotation" and job["status"] == "completed",
            "Every annotation job must be completed")
    require(meta["subset"] == "review" and meta["data"].get("custom_segments")
            and job["files"] == filenames and job["start_frame"] == 0
            and job["stop_frame"] == len(filenames) - 1, "Review frame order mismatch")
    deleted = set(meta["data"]["deleted_frames"])
    require(all(type(i) is int and 0 <= i < len(filenames) for i in deleted),
            "Bad excluded frame")
    labels, = json.loads(archive.read(prefix + "annotations.json"))
    require(not any(labels.get(k) for k in ("tags", "tracks", "intervals")),
            "Only rectangles are supported")
    frames = [[] for _ in filenames]
    for shape in labels["shapes"]:
        i = shape["frame"]
        require(type(i) is int and 0 <= i < len(filenames), "Unknown frame")
        require(shape["label"] == "enemy" and shape["type"] == "rectangle"
                and not shape.get("outside") and not shape.get("rotation")
                and not shape.get("elements"), "Unexpected shape")
        box = rectangle(shape["points"])
        require(box not in frames[i], "Duplicate box")
        frames[i].append(box)
    return {name: frames[i] for i, name in enumerate(filenames) if i not in deleted}


def yolo(box):
    x, y, u, v = box
    values = ((x+u)/3840, (y+v)/2160, (u-x)/1920, (v-y)/1080)
    return "0 " + " ".join(f"{n:.10f}" for n in values) + "\n"


def stage(batch, inventory, reviewed, out, *, confirmed=False, outcomes=None):
    """Build an isolated YOLO addition. Never edit a dataset or start training."""
    require(confirmed, "Confirm full review, including images without any boxes")
    require(not out.exists() and not out.is_symlink(), "Use a new output directory")
    folders, rows = check_inputs(batch, inventory)
    frames = {}
    with ZipFile(reviewed) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate archive entry")
        project = json.loads(z.read("project.json"))
        label, = project["labels"]
        require(label["name"] == "enemy" and label["type"] == "rectangle",
                "Wrong label schema")
        tasks = [p for p in names if re.fullmatch(r"task_[0-9]+/task\.json", p)]
        seen = set()
        for path in tasks:
            prefix = path[:-len("task.json")]
            meta = json.loads(z.read(path))
            name = meta["name"]
            require(name in folders and name not in seen, "Unknown or repeated recording")
            seen.add(name)
            filenames = [p.name for p in folders[name]]
            boxes = reviewed_boxes(z, prefix, meta, filenames)
            for filename in filenames:
                digest = sha256(z.read(prefix + "data/" + filename)).hexdigest()
                require(rows[filename]["sha256"] == digest, "Backup image mismatch")
            frames.update(boxes)
        require(seen == set(folders), "Incomplete project")
    if outcomes is not None:
        # A missing box on an ambiguous frame must never imply a reviewed negative.
        require(outcomes and outcomes.keys() <= rows.keys(), "Unknown or empty review group")
        for name, outcome in outcomes.items():
            actual = "exclude" if name not in frames else ("positive" if frames[name] else "empty")
            require(actual == outcome, f"Review disagrees with CVAT for {name}")
    count = sum(map(len, frames.values()))
    require(count > 0, "Empty project cannot be used for additional training")
    # Finish all checks before writing any new labels, including negative examples.
    images, labels = out / "images/train", out / "labels/train"
    out.mkdir(parents=True, exist_ok=False)
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for filename, boxes in frames.items():
        path = batch / "images" / rows[filename]["recording"] / filename
        data = path.read_bytes()
        require(sha256(data).hexdigest() == rows[filename]["sha256"], "Source changed")
        (images / filename).write_bytes(data)
        (labels / path.with_suffix(".txt").name).write_text(
            "".join(yolo(box) for box in boxes), encoding="ascii")
    report = dict(images=len(frames), excluded=len(rows)-len(frames),
                  empty=sum(not boxes for boxes in frames.values()), boxes=count)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=Path, required=True, help="v25 batch directory")
    cli.add_argument("--inventory", type=Path, required=True, help="v24 inventory directory")
    cli.add_argument("--out", type=Path, required=True)
    sub = cli.add_subparsers(dest="action", required=True)
    draft = sub.add_parser("draft", help="Package auto-labeled review copies")
    draft.add_argument("--project", required=True)
    draft.add_argument("--drafts", type=Path, required=True)
    ready = sub.add_parser("stage", help="Export a review-complete project as a train-only addition")
    ready.add_argument("--backup", type=Path, required=True)
    ready.add_argument("--reviewed-including-empty", action="store_true",
                       help="Confirm all retained frames were reviewed, including negatives")
    args = cli.parse_args()
    if args.action == "draft":
        result = make_draft(args.batch, args.inventory, args.drafts, args.out, args.project)
    else:
        result = stage(args.batch, args.inventory, args.backup, args.out,
                       confirmed=args.reviewed_including_empty)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
