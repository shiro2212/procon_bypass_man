"""Describe overlap on fixed data. No training selection, partition changes or new predictions."""
from itertools import pairwise
from statistics import median

from enemy_validation import require, unique, write


def intervals(rows, gap):
    times = sorted((r["recording"], r["pts"]) for r in rows)
    return int(bool(times)) + sum(a != b or y-x > gap for (a, x), (b, y) in pairwise(times))


def inventory(label, rows):
    small = [r for r in rows if r["height"] < 50]
    return dict(group=label, images=len(rows), recordings=len({r["recording"] for r in rows}),
                anchors=len({r["anchor"] for r in rows}), intervals_500ms=intervals(rows, .5),
                intervals_1s=intervals(rows, 1.), below50=len(small),
                small_anchors=len({r["anchor"] for r in small}), small_intervals_500ms=intervals(small, .5),
                small_intervals_1s=intervals(small, 1.), dark_boxes=sum(r["bright_box"] < .2 for r in rows),
                capped=sum(r["within_cap"] for r in rows), capped_small=sum(r["within_cap"] for r in small),
                min_height=min((r["height"] for r in rows), default=None),
                max_height=max((r["height"] for r in rows), default=None))


def inventory_groups(candidates, validation):
    days = {r["recording"][:8] for r in validation}
    stages = {r["stage"] for r in validation if r["alias"] in "HI"}
    groups = dict(all=candidates, capped=[r for r in candidates if r["within_cap"]],
                  same_purple_stage=[r for r in candidates if r["stage"] in stages],
                  other_than_HI=[r for r in candidates if r["stage"] not in stages],
                  separate_day=[r for r in candidates if r["recording"][:8] not in days])
    for rec in sorted({r["recording"] for r in candidates}):
        groups[rec] = [r for r in candidates if r["recording"] == rec]
    return [inventory(label, rows) for label, rows in groups.items()]


def duplicates(group, rows):
    return dict(group=group, pairs=len(rows), pixel_equal=sum(r["same_pixels"] for r in rows),
                mae_below9=sum(r["score"] < 9 for r in rows), min_mae=min(r["score"] for r in rows))


def similarity(label, rows):
    wide = [r for r in rows if r["spread"] >= 2]
    return dict(group=label, candidates=len({r["candidate"] for r in rows}), pairs=len(rows),
                matched_pairs=sum(r["inliers"] > 0 for r in rows), multiple_cells=len(wide),
                multiple_candidates=len({r["candidate"] for r in wide}),
                multiple_below50=len({r["candidate"] for r in wide if r["height"] < 50}),
                peak=max(r["inliers"] for r in rows), median_bright_gap=median(r["background_gap"] for r in rows),
                min_mae=min(r["score"] for r in rows))


def contrasts(pairs, stages):
    """Compare each of the same 61 images to 32 same-stage and 32 other-stage purple stills."""
    grouped = {}
    for row in pairs:
        key = row["recording"] + "/" + row["alias"]
        grouped.setdefault(key, []).append(row)
    purple = [r for r in pairs if r["stage"] in stages and r["alias"] in "HI"]
    for alias in ("HI", "H", "I"):
        for relation in ("same", "different"):
            grouped[alias + "/" + relation] = [r for r in purple if r["alias"] in alias
                                               and r["stage_relation"] == relation]
    for key in ("same", "different", "unknown"):
        grouped["all/" + key] = [r for r in pairs if r["stage_relation"] == key]
    return [similarity(label, rows) for label, rows in grouped.items()]


def evaluation(label, aliases, targets, frames, floor):
    boxes = [r for r in targets if r["alias"] in aliases]
    subset = [r for r in frames if r["window"][0] in aliases]
    purple = [float(r["height"]) for r in boxes if r["ink"] == "purple"]
    require(sum(int(r["truth"]) for r in subset) == len(boxes), "Unmatched targets")
    return dict(group=label, aliases=aliases, frames=len(subset), targets=len(boxes),
                below50=sum(float(r["height"]) < 50 for r in boxes), purple=len(purple),
                purple_below50=sum(h < 50 for h in purple),
                purple_small_below_candidate_min=sum(h < 50 and h < floor for h in purple),
                original_hits=sum(int(r["hits"]) for r in subset),
                original_unmatched=sum(int(r["unmatched"]) for r in subset))


def day_groups(validation, candidates, training):
    days = {r["alias"]: r["recording"][:8] for r in validation}
    new = {r["recording"][:8] for r in candidates}
    old = {r["recording"][:8] for r in training if r["split"] in ("base", "v31")}

    def remaining(excluded):
        return "".join(sorted(a for a, day in days.items() if day not in excluded))

    return dict(all=remaining(set()), exclude_candidate_days=remaining(new),
                exclude_training_days=remaining(old), exclude_both=remaining(new | old))


def report(out, candidates, validation, pairs, within, targets, frames, training):
    by_frame = unique(frames, lambda r: (r["window"][0], int(r["frame"])))
    require(set(by_frame) == {(r["alias"], r["frame"]) for r in validation}, "Trace mismatch")
    require(len(targets) == 80 and all((r["alias"], int(r["frame"])) in by_frame for r in targets)
            and all((r["alias"] in "HI") == (r["ink"] == "purple") for r in targets), "Bad reference")
    floor = min(r["height"] for r in candidates)
    evaluation_groups = day_groups(validation, candidates, training)
    for alias in sorted({r["alias"] for r in validation}):
        evaluation_groups[alias] = alias
    write(out / "evaluation.csv", [evaluation(k, v, targets, frames, floor)
                                    for k, v in evaluation_groups.items()])
    write(out / "inventory.csv", inventory_groups(candidates, validation))
    write(out / "duplicates.csv", [duplicates("cross", pairs)] + [
        duplicates(key, [r for r in within if r["group"] == key]) for key in ("candidate", "validation")])
    stages = {r["stage"] for r in validation if r["alias"] in "HI"}
    write(out / "similarity.csv", contrasts(pairs, stages))
    write(out / "small.csv", [dict(alias=r["alias"], frame=r["frame"], target=r["target"],
                                   height=r["height"], candidate_min=floor,
                                   below_min=float(r["height"]) < floor, original_result=r["result"])
                              for r in targets if r["ink"] == "purple" and float(r["height"]) < 50])
    dates = []
    for alias in sorted({r["alias"] for r in validation}):
        row = next(r for r in validation if r["alias"] == alias)
        day = row["recording"][:8]
        train = [t for t in training if t["recording"][:8] == day and t["split"] in ("base", "v31")]
        dates.append(dict(alias=alias, recording=row["recording"], stage=row["stage"], day=day,
                          candidate_images=sum(r["recording"][:8] == day for r in candidates),
                          training_recordings=len({t["recording"] for t in train}),
                          training_images=sum(int(t["frames"]) for t in train),
                          training_boxes=sum(int(t["boxes"]) for t in train)))
    write(out / "days.csv", dates)

def other_days(survey, keyframes, validation, training):
    """Count archived survey results only. A missing HUD is not a negative example."""
    scanned = unique(keyframes, lambda r: r["recording"])
    val_days = {r["recording"][:8] for r in validation}
    train_days = {r["recording"][:8] for r in training if r["split"] in ("base", "v31")}
    separate = [r for r in survey if r["role"] == "separate"]
    days = {r["recording"][:8] for r in separate}
    require(days.isdisjoint(val_days), "Overlap with validation day")
    for day in sorted(days):
        rows = [r for r in separate if r["recording"].startswith(day)]
        retry = [scanned[r["recording"]] for r in rows if r["status"] == "insufficient"]
        durations = [float(r["duration"]) for r in rows if r["duration"]]
        yield dict(day=day, in_training=day in train_days, recordings=len(rows),
                   unreadable=sum(r["status"] == "unreadable" for r in rows),
                   under_60s=sum(x < 60 for x in durations), from_60s=sum(x >= 60 for x in durations),
                   sampled=sum(int(r["sampled"]) for r in rows),
                   readable=sum(int(r["readable"]) for r in rows),
                   keyframes=sum(int(r["frames"]) for r in retry),
                   readable_keyframes=sum(int(r["readable"]) for r in retry),
                   purple_confirmed=sum(r["ink"] == "purple" for r in rows + retry))
