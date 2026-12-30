"""Post-hoc, paired scoring of v40 and v41. Never make a tracking decision here."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import re
from statistics import median

from enemy_aim_changes import review
from enemy_aim_replay import STEP, windows
from enemy_aim_score import KEYS, STAGES, aggregate, frame_scores, inside
from enemy_aim_track import LATENCY
from enemy_lock_audit import audit_delays, gallery
from enemy_lock_replay import pinned
from enemy_track import iou
from enemy_validation import read, require, write


def densify(plan, seeds):
    """Interpolate only within a visually reviewed, unbroken extra enemy segment."""
    groups = defaultdict(dict)
    for seed in seeds:
        w, frame, ref = seed["window"], int(seed["frame"]), seed["ref"]
        require(w in plan and plan[w][0] <= frame < plan[w][1], "Out of validation range")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", ref), "Invalid visual ID")
        box = [float(seed[k]) for k in KEYS]
        x, y, u, v = box
        require(0 <= x < u <= 1920 and 0 <= y < v <= 1080, "Invalid visual box")
        track = groups[w, ref]
        require(frame not in track, "Duplicate visual point")
        track[frame] = box

    result = defaultdict(list)
    for (w, ref), track in sorted(groups.items()):
        indices = sorted(track)
        require(len(indices) >= 2, "Need a pair of observations")
        for a, b in zip(indices, indices[1:]):
            require(b-a <= 6, "Split ambiguous or unobserved stretches")
            for i in range(a, b):
                box = [x+(y-x)*(i-a)/(b-a) for x, y in zip(track[a], track[b])]
                result[w, i].append(dict(ref="extra-"+w+"-"+ref, offset=i-a, box=box))
        result[w, b].append(dict(ref="extra-"+w+"-"+ref, offset=0, box=track[b]))
    return result


def old_labels(base):
    source = base/"references.csv"
    pinned([source], "9bfc4b550cc1643e558f7f418fbfebef6d3c8519d908ea90909ad8bf17023536")
    result = defaultdict(list)
    for r in read(source):
        result[r["window"], int(r["frame"])].append(
            dict(ref=r["ref"], offset=int(r["offset"]), box=[float(r[k]) for k in KEYS]))
    return result


def durations(rows, key):
    """Do not bridge an unscored frame, an ID change, or a window boundary."""
    for (w, value), group in groupby(rows, key=lambda r: (r["window"], key(r))):
        if value is not None:
            seq = list(group)
            yield dict(window=w, start=seq[0]["frame"], end=seq[-1]["frame"],
                       frames=len(seq), seconds=sum(x["dt"] for x in seq))


def extensions(a, b):
    extra = [dict(r, extra=r["id"] if not p["box"] else None) for p, r in zip(a, b)]
    return list(durations(extra, lambda r: r["extra"]))


def matched(r):
    """A geometric agreement with an independent reference, not a guaranteed identity."""
    if r["box"] is None:
        return None
    hits = [(iou(r["box"], x["box"]), x["ref"]) for x in r["refs"] if inside(r["center"], x["box"])]
    if hits:
        overlap, ref = max(hits)
        if overlap >= .25:
            return r["id"], ref
    return None


def score(group, version, subset, rows):
    stats = aggregate(group, rows)
    tracks = [d["seconds"] for d in durations(rows, lambda r: r["id"])]
    spans = list(durations(rows, lambda r: True if r["refs"] else None))
    aligned = list(durations(rows, matched))
    seconds = sum(d["seconds"] for d in aligned)
    return dict(version=version, subset=subset, **stats, selected_runs=len(tracks),
                median_ms=1000*median(tracks) if tracks else None,
                over_latency=sum(t >= LATENCY for t in tracks),
                spans_15=sum(d["frames"] >= 15 for d in spans),
                spans_30=sum(d["frames"] >= 30 for d in spans),
                max_span_frames=max((d["frames"] for d in spans), default=0),
                aligned_s=seconds, aligned_pct=100*seconds/stats["scored_s"] if spans else None,
                aligned_frames=sum(d["frames"] for d in aligned),
                longest_aligned_s=max((d["seconds"] for d in aligned), default=0),
                aligned_15=sum(d["frames"] >= 15 for d in aligned))


def annotate(traces, refs):
    for rows in traces.values():
        for row in rows:
            row["refs"] = refs.get((row["window"], row["frame"]), [])
        frame_scores(rows)


def compared_frames(traces):
    for a, b in zip(traces[40], traces[41]):
        if a["refs"]:
            yield dict(window=a["window"], frame=a["frame"], seconds=a["dt"],
                       direct=any(x["offset"] == 0 for x in a["refs"]),
                       extra=a["refs"][0]["ref"].startswith("extra-"),
                       aligned40=bool(matched(a)), aligned41=bool(matched(b)),
                       aim40=a["delayed_hit"], aim41=b["delayed_hit"], fixed=a["fixed_hit"])


def viewer(root, traces):
    clips = []
    for window, group in groupby(zip(traces[40], traces[41]), key=lambda p: p[0]["window"]):
        frames = []
        for old, new in group:
            frame = {k:new[k] for k in ("frame", "pts", "id", "box", "refs", "event", "method")}
            frame.update({k+"40":old[k] for k in ("id", "box", "event")})
            frame.update(x=new["delayed"][0], y=new["delayed"][1],
                         x40=old["delayed"][0], y40=old["delayed"][1])
            frames.append(frame)
        clips.append(dict(window=window, stage=STAGES[window[0]], src=f"clips/{window}.mp4", frames=frames))
    template = Path(__file__).with_name("enemy_lock.html").read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "Unexpected viewer")
    data = json.dumps(dict(clips=clips), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (root/"review.html").write_text(template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8")


def compare(v24, v34, base, root, seeds, decisions=None, checks=None):
    plan = windows(v24, v34)
    original = old_labels(base)
    extra = densify(plan, read(seeds))
    require({w[0] for w, i in extra} == set(STAGES), "Missing review recording")
    # An existing scored frame is never replaced or enlarged by new annotations.
    common = {**extra, **original}
    traces = {40: [], 41: []}
    for w, (start, end) in plan.items():
        log = json.loads((root/"records"/(w+".json")).read_text())
        for version, field in ((40, "before"), (41, "rows")):
            rows = log[field]
            require([r["frame"] for r in rows] == list(range(start-STEP, end))
                    and all(r["window"] == w for r in rows), "Incomplete trace")
            traces[version].extend(rows[STEP:])
        require(all(a["pts"] == b["pts"] and a["dt"] == b["dt"] > 0
                    for a, b in zip(log["before"], log["rows"])), "Time mismatch")

    table = []
    for subset, refs in (("original", original), ("extra", extra), ("common", common)):
        annotate(traces, refs)
        for version, rows in traces.items():
            table.append(score("all", version, subset, rows))
            for stage in sorted(STAGES):
                table.append(score(stage, version, subset, [r for r in rows if r["window"][0] == stage]))
    write(root/"summary.csv", table)
    write(root/"scored.csv", list(compared_frames(traces)))
    write(root/"references.csv", [dict(window=w, frame=i, ref=r["ref"], offset=r["offset"],
                                       **dict(zip(KEYS, r["box"]))) for (w, i), boxes in sorted(common.items())
                                  for r in boxes])
    write(root/"spans.csv", list(durations(traces[40], lambda r: True if r["refs"] else None)))
    stretches = extensions(traces[40], traces[41])
    write(root/"extensions.csv", stretches)
    gallery(root, stretches, read(checks) if checks else ())
    audit_delays(base, root, plan, common, matched)
    write(root/"aligned.csv", [dict(version=v, **span) for v, rows in traces.items()
                                for span in durations(rows, matched)])
    write(root/"windows.csv", [score(w, v, "common", list(group)) for v, rows in traces.items()
                                for w, group in groupby(rows, lambda r: r["window"])])
    viewer(root, traces)
    review(root, read(root/"switches.csv"), read(decisions) if decisions else (), version=41)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("v24", "v34", "base", "root", "seeds", "decisions", "checks"):
        p.add_argument("--"+key, type=Path, required=key not in ("decisions", "checks"))
    compare(**vars(p.parse_args()))
