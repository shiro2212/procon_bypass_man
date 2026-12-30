"""Paired, fixed-reference comparison of D4 v41 and v42. Post-run audits only."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
from statistics import median

from enemy_aim_changes import review, switches
from enemy_aim_replay import STEP, windows
from enemy_aim_score import KEYS, STAGES
from enemy_lock_audit import delay_stats
from enemy_lock_replay import pinned
from enemy_lock_score import annotate, matched, score
from enemy_recovery_audit import classify, continuity, differences, gallery, key, return_times, reviewed_stats
from enemy_validation import read, require, write


def viewer(root, traces):
    clips = []
    for w, group in groupby(zip(traces[41], traces[42]), key=lambda pair:pair[0]["window"]):
        frames = []
        for a,b in group:
            frame = {k:b[k] for k in ("frame","pts","id","box","refs","event","method")}
            frame.update({k+"41":a[k] for k in ("id","box","event")})
            frame.update(x=b["delayed"][0], y=b["delayed"][1], x41=a["delayed"][0], y41=a["delayed"][1],
                         blocked=bool(b["audit"].get("blocked")), resumed=bool(b["audit"].get("resumed")))
            frames.append(frame)
        clips.append(dict(window=w, stage=STAGES[w[0]], src=f"clips/{w}.mp4", frames=frames))
    template = Path(__file__).with_name("enemy_recovery.html").read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "Unexpected viewer")
    data = json.dumps(dict(clips=clips), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (root/"review.html").write_text(template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8")


def paired_rows(traces):
    for a,b in zip(traces[41],traces[42]):
        if not a["refs"]:
            continue
        yield dict(window=a["window"], frame=a["frame"], seconds=a["dt"],
                   direct=any(x["offset"] == 0 for x in a["refs"]),
                   aligned41=bool(matched(a)), aligned42=bool(matched(b)),
                   aim41=a["delayed_hit"], aim42=b["delayed_hit"], fixed=a["fixed_hit"])


def result(label, version, rows, classes):
    stats = score(label,version,"common",rows)
    if classes is not None:
        stats.update(reviewed_stats(rows))
        outcomes = Counter(classes[f"{r['window']}-{r['frame']}"] for r in rows if r["event"]=="switch")
        stats.update(wrong=outcomes["wrong"], same=outcomes["same"], uncertain=outcomes["unknown"],
                     different=outcomes["different"], non_enemy=outcomes["false"])
    return stats


def run(v24, v34, base, previous, root, checks=None):
    plan = windows(v24,v34)
    pinned([previous/"references.csv"], "63e7b5f9c48e127c186047ea77d5cb5a4518c5c785425987e9eed8426c0fc77f")
    pinned([base/"detections"/(w+".csv") for w in plan],
           "02896a197d8ca347fc2d1a1702f911760a36526219c6cfc3f9cf2f347f398c1a")
    refs = defaultdict(list)
    for r in read(previous/"references.csv"):
        refs[key(r)].append(dict(ref=r["ref"], offset=int(r["offset"]), box=[float(r[k]) for k in KEYS]))
    measured = median(float(r["ms"]) for w in plan for r in read(base/"detections"/(w+".csv")))/1000
    warmup = {}
    traces, delays, changes = {41:[], 42:[]}, [], []
    for w, (start,end) in plan.items():
        log = json.loads((root/"records"/(w+".json")).read_text())
        for v, field in ((41,"before"), (42,"rows")):
            rows = log[field]
            require([r["frame"] for r in rows] == list(range(start-STEP,end))
                    and all(r["window"] == w for r in rows), "Missing frames")
            annotate({v:rows}, refs)
            traces[v].extend(rows[STEP:])
            for delay in (0.,.1,.2693,measured):
                delays.append(delay_stats(rows,v,delay,matched))
        warmup.update({key(r):r for r in log["rows"][:STEP]})
        require(all(a["pts"] == b["pts"] and a["dt"] == b["dt"] > 0
                    for a,b in zip(log["before"],log["rows"])), "Time mismatch")
        changes.extend(w+"-"+str(b["frame"]) for a,b in switches(log["rows"],start))
    require(changes == [r["key"] for r in read(root/"switches.csv")], "Switch keys changed")
    decisions = read(checks/"decisions.csv") if checks else []
    if checks:
        require(len(decisions) == len(changes), "Incomplete switch review")
        classify(traces,checks)
        write(root/"reacquired.csv", list(return_times(previous,traces,warmup)))
        write(root/"continuity.csv", list(continuity(traces)))
    review(root,read(root/"switches.csv"),decisions,version=42)
    summary, detail = [], []
    for v, rows in traces.items():
        data = read(previous/"decisions.csv") if v == 41 else decisions
        classes = {r["key"]:r["classification"] for r in data} if checks else None
        summary.append(result("all",v,rows,classes))
        for stage in sorted(STAGES):
            summary.append(result(stage,v,[r for r in rows if r["window"][0] == stage],classes))
        for w, group in groupby(rows, key=lambda r:r["window"]):
            detail.append(result(w,v,list(group),classes))
    changed = list(differences(traces))
    write(root/"summary.csv",summary)
    write(root/"windows.csv",detail)
    write(root/"scored.csv",list(paired_rows(traces)))
    write(root/"latency.csv",delays)
    write(root/"differences.csv",changed)
    gallery(root,changed)
    viewer(root,traces)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("v24","v34","base","previous","root","checks"):
        p.add_argument("--"+name,type=Path,required=name!="checks")
    run(**vars(p.parse_args()))
