"""Revisit only unresolved v27 frames, without changing any CVAT annotations."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import enemy_context as context
from enemy_mine import write
from enemy_review import check_inputs, require, stage

OFFSETS = (-24, -18, -12, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 12, 18, 24)
ACTIONS = ("revise", "check", "keep", "exclude")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def held_rows(batch, inventory, previous):
    """Bind the review queue to both v27 exports, never infer holds from missing boxes."""
    _, rows = check_inputs(batch, inventory)
    proposals = context.indexed(load(previous / "compare/drafts.json"), rows)
    decisions = context.indexed(load(previous / "decisions.json"), rows)
    jobs = context.job_links(previous / "jobs.csv", rows)
    held = {}
    for name, row in rows.items():
        before = proposals[name]
        delta = context.compare(row, before, decisions[name])
        require(not delta["changed"] and before["hold"] == (delta["status"] == "hold")
                and (before["hold"] or not delta["hints"]), "Inconsistent v27 exports")
        if before["hold"]:
            task, job = jobs[row["recording"]]
            held[name] = dict(row, before=delta["boxes"], note=delta["note"], task=task, job=job)
    require(held, "No pending reviews")
    return held


def outcomes(held, path):
    entries = context.indexed(load(path), held)
    result = {}
    for name, row in held.items():
        entry = entries[name]
        for field in ("task", "job", "task_frame"):
            require(type(entry[field]) is int and entry[field] == int(row[field]),
                    "Review refers to a different CVAT frame")
        require(entry["outcome"] in ("positive", "empty", "exclude"),
                "Complete every hold, including images without boxes")
        result[name] = entry["outcome"]
    return result


def suggestion(row, action):
    require(type(action["task_frame"]) is int and action["task_frame"] == int(row["task_frame"]),
            "Wrong task frame")
    decision = action["decision"]
    boxes = context.checked_boxes(action["boxes"])
    require(decision in ACTIONS and (decision == "revise") == (boxes != row["before"]),
            "Only revisions may change boxes")
    focus = context.checked_boxes(action["focus"])
    require(focus and isinstance(action["evidence"], str) and action["evidence"].strip(),
            "Missing focus area or evidence")
    return dict(before=row["before"], boxes=boxes, focus=focus, decision=decision,
                evidence=action["evidence"], note=row["note"], task=row["task"], job=row["job"])


def review(held, directory, suggestions, out):
    require(not out.exists() and not out.is_symlink(), "Use a new report directory")
    records = context.indexed(load(directory / "index.json"), held)
    actions = context.indexed(load(suggestions), held)
    frames = directory / "frames"
    require(not frames.is_symlink(), "Linked context directory")
    items = []
    for name, row in held.items():
        record = records[name]
        context.verify_strip(record, row, frames, offsets=OFFSETS)
        items.append(dict(record, **suggestion(row, actions[name])))
    items.sort(key=lambda r: (ACTIONS.index(r["decision"]), r["recording"], r["task_frame"]))
    stats = dict(held=len(items), without_boxes=sum(not r["before"] for r in items),
                 decisions=dict(Counter(r["decision"] for r in items)),
                 added=sum(len(set(r["boxes"]) - set(r["before"])) for r in items),
                 removed=sum(len(set(r["before"]) - set(r["boxes"])) for r in items))
    relative = os.path.relpath(frames.resolve(), out.resolve())
    payload = json.dumps(dict(items=items, directory=Path(relative).as_posix()),
                         ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    require(template.count("/*REVIEW_DATA*/") == 1, "Invalid review template")
    keys = ("recording", "task", "job", "task_frame", "filename", "decision")
    table = [dict({k: r[k] for k in keys}, before=len(r["before"]), boxes=len(r["boxes"]))
             for r in items]
    out.mkdir(parents=True, exist_ok=False)
    write(out / "queue.csv", table)
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    (out / "review.html").write_text(template.replace("/*REVIEW_DATA*/", payload), encoding="utf-8")
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("batch", "inventory", "previous", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    commands = cli.add_subparsers(dest="action", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--video", type=Path, action="append", required=True)
    page = commands.add_parser("review")
    page.add_argument("--context", type=Path, required=True)
    page.add_argument("--suggestions", type=Path, required=True)
    export = commands.add_parser("stage")
    export.add_argument("--backup", type=Path, required=True)
    export.add_argument("--outcomes", type=Path, required=True)
    export.add_argument("--reviewed-including-empty", action="store_true")
    args = cli.parse_args()
    held = held_rows(args.batch, args.inventory, args.previous)
    if args.action == "extract":
        print(context.context(args.batch, args.inventory, args.video, args.out,
                              selected=set(held), offsets=OFFSETS), "held frames")
    elif args.action == "review":
        print(review(held, args.context, args.suggestions, args.out))
    else:
        print(stage(args.batch, args.inventory, args.backup, args.out,
                    confirmed=args.reviewed_including_empty, outcomes=outcomes(held, args.outcomes)))


if __name__ == "__main__":
    main()
