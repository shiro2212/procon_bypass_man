"""Review a D4 batch in temporal context. No CVAT writes or training."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv

from enemy_mine import read, sample, validate_sources
from enemy_review import check_inputs, rectangle, require

OFFSETS = (-8, -3, 0, 3, 8)


def prepare(batch, inventory, videos):
    folders, rows = check_inputs(batch, inventory)
    checked = validate_sources(read(inventory / "manifest.csv"),
                               json.loads((inventory / "plan.json").read_text()), videos)
    require({v.stem for v in checked} == set(folders), "Expected exactly the selected recordings")
    work = []
    for video in checked:
        targets = {}
        for path in folders[video.stem]:
            row = rows[path.name]
            index = int(row["frame"])
            require(index >= -min(OFFSETS) and isfinite(float(row["pts"]))
                    and path.name == f"{video.stem}_{index:06d}.jpg", "Frame index mismatch")
            targets[index] = row
        work.append((video, targets))
    return work


def extract(video, targets, directory, *, offsets=OFFSETS):
    require(targets and min(targets) + min(offsets) >= 0, "Missing earlier context")
    indices = sorted({i + d for i in targets for d in offsets})
    photos = {}
    for frame, value in sample(video, 1, indices=indices):
        if frame is None:
            require(len(value) == len(indices) and sorted(photos) == indices,
                    "Missing context frames")
            times = dict(zip(indices, value))
            break
        ok, encoded = cv.imencode(".jpg", value, [cv.IMWRITE_JPEG_QUALITY, 96])
        require(ok, "Cannot encode context frame")
        payload = encoded.tobytes()
        digest = sha256(payload).hexdigest()
        if frame in targets:
            require(digest == targets[frame]["sha256"], "Selected image differs from recording")
        name = f"{video.stem}_{frame:06d}.jpg"
        (directory / name).write_bytes(payload)
        photos[frame] = dict(filename=name, sha256=digest)
    else:
        raise ValueError("No presentation times")
    result = []
    for index, row in targets.items():
        require(abs(float(row["pts"]) - times[index]) <= 1e-6, "Selected timestamp mismatch")
        strip = [dict(photos[index+d], frame=index+d, pts=times[index+d],
                      offset=d, ms=round((times[index+d]-times[index])*1000, 3)) for d in offsets]
        require(all(a["pts"] < b["pts"] for a, b in zip(strip, strip[1:])),
                "Unordered timestamps")
        result.append(dict(recording=video.stem, task_frame=int(row["task_frame"]),
                           filename=row["filename"], sha256=row["sha256"], strip=strip))
    return result


def context(batch, inventory, videos, out, *, selected=None, offsets=OFFSETS):
    work = prepare(batch, inventory, videos)
    if selected is not None:
        work = [(video, {i: r for i, r in targets.items() if r["filename"] in selected})
                for video, targets in work]
        require(selected and {r["filename"] for _, targets in work for r in targets.values()}
                == set(selected), "Unknown or empty frame selection")
    require(not out.exists() and not out.is_symlink(), "Use a new context directory")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp)
        frames = staging / "frames"
        frames.mkdir()
        records = []
        for video, targets in work:
            if not targets:
                continue
            records.extend(extract(video, targets, frames, offsets=offsets))
            print(video.stem, len(targets), flush=True)
        records.sort(key=lambda r: (r["recording"], r["task_frame"]))
        (staging / "index.json").write_text(json.dumps(records, allow_nan=False))
        staging.rename(out)
    return len(records)


def indexed(items, rows):
    require(isinstance(items, list), "Expected a list of review records")
    result = {item["filename"]: item for item in items}
    require(len(items) == len(result) and result.keys() == rows.keys(), "Incomplete review")
    require(all(item["sha256"] == rows[name]["sha256"] for name, item in result.items()),
            "Stale review input")
    return result


def verify_strip(record, row, frames, *, offsets=OFFSETS):
    require(record["recording"] == row["recording"]
            and type(record["task_frame"]) is int
            and record["task_frame"] == int(row["task_frame"]), "Wrong recording or task frame")
    strip = record["strip"]
    require(tuple(p["offset"] for p in strip) == offsets, "Wrong context order")
    middle = strip[offsets.index(0)]
    require(middle["filename"] == row["filename"] and middle["sha256"] == row["sha256"]
            and abs(middle["pts"] - float(row["pts"])) <= 1e-6, "Wrong center image")
    previous = None
    for p in strip:
        i = int(row["frame"]) + p["offset"]
        require(p["frame"] == i and i >= 0 and p["filename"] == f"{row['recording']}_{i:06d}.jpg",
                "Wrong context frame")
        require(isfinite(p["pts"]) and (previous is None or p["pts"] > previous)
                and p["ms"] == round(1000*(p["pts"] - middle["pts"]), 3), "Bad time offset")
        previous = p["pts"]
        path = frames / p["filename"]
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == p["sha256"],
                "Context image mismatch")


def checked_boxes(boxes):
    require(isinstance(boxes, list), "Expected a list of boxes")
    result = [rectangle(box) for box in boxes]
    require(len(result) == len(set(result)), "Duplicate rectangle")
    return sorted(result)


def compare(row, before, after):
    status = after["status"]
    require(status in ("positive", "empty", "hold"), "Unknown review outcome")
    old, new = checked_boxes(before["boxes"]), checked_boxes(after["boxes"])
    hints = checked_boxes(before["uncertain"])
    require(type(before["hold"]) is bool, "Invalid review flag")
    require(status == "hold" or bool(new) == (status == "positive"), "Box count disagrees with review")
    require(isinstance(after["note"], str) and after["note"].strip(), "Missing review reason")
    require(type(after["frame"]) is int and after["frame"] == int(row["task_frame"]),
            "Review frame mismatch")
    return dict(before=old, boxes=new, hints=hints, status=status, note=after["note"],
                changed=old != new, priority=bool(hints or before["hold"]))


def job_links(jobs, rows):
    links = {}
    for item in read(jobs):
        key = item["recording"]
        ids = int(item["task"]), int(item["job"])
        require(min(ids) > 0 and key not in links
                and all(ids[0] != t and ids[1] != j for t, j in links.values()), "Wrong job mapping")
        links[key] = ids
    require(links.keys() == {row["recording"] for row in rows.values()}, "Missing job mapping")
    return links


def review(batch, inventory, context_dir, drafts, decisions, jobs, out):
    _, rows = check_inputs(batch, inventory)
    records = indexed(json.loads((context_dir / "index.json").read_text()), rows)
    initial = indexed(json.loads(drafts.read_text()), rows)
    revised = indexed(json.loads(decisions.read_text()), rows)
    links = job_links(jobs, rows)
    require(not out.exists() and not out.is_symlink(), "Choose a new output directory")
    report, proposals = [], []
    frames = context_dir / "frames"
    require(not frames.is_symlink(), "Linked context directory")
    for filename, row in sorted(rows.items()):
        record = records[filename]
        verify_strip(record, row, frames)
        task, job = links[record["recording"]]
        delta = compare(row, initial[filename], revised[filename])
        report.append(dict(record, **delta, task=task, job=job))
        hold = delta["status"] == "hold"
        proposals.append(dict(filename=filename, sha256=row["sha256"], boxes=delta["boxes"],
                              uncertain=delta["hints"] if hold else [], hold=hold))
    return publish(report, proposals, context_dir, out)


def publish(report, proposals, context_dir, out):
    import os
    from collections import Counter
    from enemy_mine import write

    stats = dict(images=len(report), status=dict(Counter(r["status"] for r in report)),
                 changed=sum(r["changed"] for r in report),
                 before=sum(len(r["before"]) for r in report),
                 boxes=sum(len(r["boxes"]) for r in report),
                 small=sum(b[3]-b[1] < 75 for r in report for b in r["boxes"]))
    fields = ("recording", "task", "job", "task_frame", "filename", "priority", "changed", "status")
    summary = []
    for r in report:
        entry = {k: r[k] for k in fields}
        entry.update(before=len(r["before"]), boxes=len(r["boxes"]))
        summary.append(entry)
    template = Path(__file__).with_name("enemy_context.html").read_text(encoding="utf-8")
    require(template.count("/*REVIEW_DATA*/") == 1, "Missing review template")
    # Local-only paths, no file:// fetch or remote scripts. Escape markup in notes.
    frame_dir = os.path.relpath(context_dir.resolve() / "frames", out.resolve())
    payload = json.dumps(dict(items=report, directory=Path(frame_dir).as_posix()),
                         ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    out.mkdir(parents=True, exist_ok=False)
    (out / "review.html").write_text(template.replace("/*REVIEW_DATA*/", payload), encoding="utf-8")
    (out / "drafts.json").write_text(json.dumps(proposals, indent=2))
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    write(out / "changes.csv", summary)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    extract_cli = sub.add_parser("extract")
    extract_cli.add_argument("--video", action="append", type=Path, required=True)
    page = sub.add_parser("review")
    for field in ("context", "drafts", "decisions", "jobs"):
        page.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "extract":
        print(context(args.batch, args.inventory, args.video, args.out), "selected frames")
    else:
        print(review(args.batch, args.inventory, args.context, args.drafts,
                     args.decisions, args.jobs, args.out))


if __name__ == "__main__":
    main()
