"""Post-hoc attribution for the fixed v34 validation images. No inference or changes to D4."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from enemy_pair import THRESHOLDS, digest
from enemy_track import Detection
from enemy_validation import match, overlap, read, require, write
import enemy_zoom as zoom
from enemy_zoom_trace import validate

PRIMARY, _, FLOOR = THRESHOLDS


def project(call, rows):
    """Map even sub-floor ONNX rows to screen coordinates, before any crop gates."""
    if call["stage"] == "full":
        a = rows.copy()
        a[:, [1, 3]] -= 140
        a[:, :4] *= 3
        a[:, :2] = np.maximum(a[:, :2], 0)
        a[:, 2:4] = np.minimum(a[:, 2:4], [1920, 1080])
        return a.astype(float)
    x, y, width = call["tile"]
    a = rows.astype(float)
    if call["stage"] == "grid":
        if call["flip"]:
            a[:, [0, 2]] = 320 - a[:, [2, 0]]
        a[:, :4] *= width/320
    else:
        a[:, :4] = a[:, :4]*width/320
        if call["flip"]:
            a[:, [0, 2]] = width - a[:, [2, 0]]
    a[:, :4] += [x, y, x, y]
    return a


def raw_near(calls, arrays, ref):
    """Positive-IoU raw rows, before the confidence, edge, size and seed filters."""
    x, y, u, v = ref
    for n, (call, rows) in enumerate(zip(calls, arrays)):
        a = project(call, rows)
        left, top, right, bottom = a[:, :4].T
        w = np.minimum(u, right) - np.maximum(x, left)
        h = np.minimum(v, bottom) - np.maximum(y, top)
        for j in np.flatnonzero((w > 0) & (h > 0) & (a[:, 5] == 0)):
            box = a[j, :4].tolist()
            yield dict(stage=call["stage"], call=n, row=int(j), box=box, score=float(a[j, 4]),
                       iou=overlap(ref, box))


def failures(c):
    """Explain a fused proposal using the frozen predicates; retain concurrent failures."""
    d = Detection(tuple(c["box"]), c["score"])
    f = c["colors"]
    reasons = []
    if not zoom.field(d):
        reasons.append("field")
    if not 28 <= d.height < 82:
        reasons.append("height")
    if f is None:
        reasons.append("no_features")
    else:
        if f["marker"]:
            reasons.append("teammate")
        if f["device"]:
            reasons.append("device")
        if f["enemy"] < .07:
            reasons.append("enemy_ink")
        if f["own"] > max(.18, 1.25*f["enemy"]):
            reasons.append("own_ink")
        if f["white"] >= .14 or f["area"] > .085:
            reasons.append("white")
        if f["dark"] > .58 or f["bright"] > .90:
            reasons.append("exposure")
        if d.height < 40:
            if f["enemy"] < .15:
                reasons.append("small_enemy_ink")
            if f["own"] > .12:
                reasons.append("small_own_ink")
            if f["bright"] < .05:
                reasons.append("small_dark")
        if c["full"] == 0 and f["enemy"] < .12:
            reasons.append("crop_only_ink")
    if c["flip"] < .08:
        reasons.append("flip")
    if c["other"] < .08:
        reasons.append("scale")
    if c["votes"] < 5:
        reasons.append("votes")
    if max(c["flip"], c["other"]) < .13:
        reasons.append("support")
    require(bool(c["passed"]) == (not reasons) == bool(zoom.accept_crop(d, c)), "Rule drift")
    return reasons


def similar(ref, entries, floor=0.):
    return [d for d in entries if d["score"] >= floor and overlap(ref, d["box"]) >= .5]


def top(rows):
    return max(rows, key=lambda d: d["score"], default=None)


def best(rows):
    return max((r["score"] for r in rows), default=None)


def classify(hit, raw, fused, final):
    """Mutually exclusive outcomes. Secondary weak detections must not mask a strong veto."""
    if hit:
        return "detected"
    if any(r["score"] >= PRIMARY for r in final):
        return "assignment"
    if any(r["score"] >= PRIMARY for r in raw + fused):
        return "d4"
    if any(r["score"] >= FLOOR for r in raw + fused + final):
        return "weak"
    return "no_candidate"


def trace_gate(call, candidate, original):
    """First crop geometry filter before voting, never applied to the detector."""
    if call["stage"] == "full":
        return "full"
    a, b, c, d = original[:4]
    x, y, u, v = candidate["box"]
    if call["stage"] == "grid":
        if not (2 < a < c < 318 and 2 < b < d < 318):
            return "grid_edge"
        return "view" if 18 <= v-y <= 150 and u-x >= 8 else "grid_size"
    if not (0 < a < c < 320 and 0 < b < d < 320):
        return "center_edge"
    if not zoom.valid(Detection((x, y, u, v), candidate["score"])):
        return "center_size"
    return "view" if overlap(call["peak"], candidate["box"]) >= .32 else "other_peak"


def check_projection(info, raw):
    """Replay every coordinate conversion and admission gate against the actual v34 views."""
    reconstructed = dict(full=[], grid=[], center=[])
    for call, array in zip(info["calls"], raw):
        key = call["stage"]
        require(key in reconstructed, "Unknown inference stage")
        rows = array[(array[:, 5] == 0) & (array[:, 4] >= FLOOR)]
        for original, scaled in zip(rows, project(call, rows)):
            d = dict(box=scaled[:4].tolist(), score=float(scaled[4]))
            if key == "full":
                reconstructed[key].append(d)
            elif d["score"] <= 1 and trace_gate(call, d, original) == "view":
                reconstructed[key].append(dict(detection=d, tile=call["tile"], mirrored=call["flip"]))
    for name, values in reconstructed.items():
        require(values == info[name], f"Coordinate or gate mismatch in {name}")


def diagnose_frame(info, arrays):
    """The annotation is used here only after the entire frame has finished inference."""
    truth, final = info["truth"], info["final"]
    visible = [d["box"] for d in final if d["score"] >= PRIMARY]
    hits = {i for i, _, _ in match(truth, visible)}
    views = [v["detection"] for k in ("grid", "center") for v in info[k]]
    audit = info["audit"]
    for j, ref in enumerate(truth):
        w = info["window"]
        identity = dict(alias=w[0], window=w, frame=info["frame"], target=j+1)
        adjacent = list(raw_near(info["calls"], arrays, ref))
        matches = [r for r in adjacent if r["iou"] >= .5]
        peak = top(matches)
        offered = [r for r in adjacent if r["score"] >= FLOOR]
        nearby = max(offered, key=lambda r: r["iou"], default=None)
        for r in offered:
            call = info["calls"][r["call"]]
            original = arrays[r["call"], r["row"]]
            r["gate"] = trace_gate(call, r, original)
        sources = {k: best(r for r in matches if r["stage"] == k) for k in ("full", "grid", "center")}
        kept = similar(ref, final)
        removed = similar(ref, audit["removed"])
        checks = similar(ref, audit["checks"])
        outcome = classify(j in hits, matches, checks, kept)
        # Reasons on different candidates can overlap. Do not count each as a separate miss.
        reasons, events = set(), []
        for c in checks:
            failed = failures(c)
            if c["passed"] and not any(c["box"] == r["box"] for r in audit["added"]):
                failed.append("superseded")
            if c["score"] >= PRIMARY:
                reasons.update(failed)
            events.append(dict(**identity, iou=overlap(ref, c["box"]), score=c["score"],
                               height=c["box"][3]-c["box"][1], passed=c["passed"],
                               votes=c["votes"], flip=c["flip"], other=c["other"], full=c["full"],
                               enemy=(c["colors"] or {}).get("enemy"), own=(c["colors"] or {}).get("own"),
                               reasons="|".join(failed)))
        reasons.update(r["reason"] for r in removed if r["score"] >= PRIMARY)
        if outcome == "d4":
            reasons.update(r["gate"] for r in matches if r["score"] >= PRIMARY
                           and r["gate"] not in ("full", "view"))
        if outcome == "d4" and not reasons:
            for r in matches:
                if r["score"] >= PRIMARY and r["stage"] != "full":
                    reasons.add("group_or_fusion" if r["gate"] == "view" else r["gate"])
            require(reasons, "Unexplained loss after a primary proposal")
        row = dict(**identity, ink="purple" if w[0] in "HI" else "yellow",
                   x1=ref[0], y1=ref[1], x2=ref[2], y2=ref[3], height=ref[3]-ref[1],
                   **sources, raw_best=best(matches), raw_source=peak["stage"] if peak else "",
                   raw_iou=peak["iou"] if peak else None,
                   max_iou_at_floor=nearby["iou"] if nearby else 0.,
                   views_best=best(similar(ref, views)), fused_best=best(checks),
                   full_removed="|".join(r["reason"] for r in removed),
                   final_best=best(kept), result=outcome,
                   primary_vetoes="|".join(sorted(reasons)) if outcome == "d4" else "")
        yield row, dict(**identity, reference=ref, best=peak, nearest=nearby,
                        matching_raw=[r for r in matches if r["score"] >= FLOOR],
                        fused=checks, removed=removed, retained=kept), events


def summary(name, size, rows):
    counts = Counter(r["result"] for r in rows)

    def coverage(keys, floor):
        return sum(any((r[k] or 0.) >= floor for k in keys.split()) for r in rows)

    return dict(group=name, size=size, enemies=len(rows),
                full025=coverage("full", FLOOR), grid025=coverage("grid", FLOOR),
                center025=coverage("center", FLOOR), any025=coverage("raw_best", FLOOR),
                full15=coverage("full", PRIMARY), grid15=coverage("grid", PRIMARY),
                center15=coverage("center", PRIMARY), any15=coverage("raw_best", PRIMARY),
                after_crop_geometry15=coverage("full views_best", PRIMARY),
                before_veto15=coverage("full fused_best", PRIMARY),
                retained025=coverage("final_best", FLOOR),
                **{k: counts[k] for k in ("no_candidate", "weak", "d4", "assignment", "detected")})


def summarize(rows):
    for group in (*"CDEFGHI", "yellow", "purple", "all"):
        subset = [r for r in rows if group in (r["alias"], r["ink"], "all")]
        for label, lo, hi in (("all", 0, 1081), ("<75", 0, 75), ("75+", 75, 1081),
                              ("<28", 0, 28), ("28-74", 28, 75)):
            yield summary(group, label, [r for r in subset if lo <= r["height"] < hi])


def analyze(trace, out):
    require(not out.exists() and not out.is_symlink(), "Choose a new output directory")
    rows, detail, events = [], [], []
    frames = read(trace / "index.csv")
    require(Counter(r["window"][0] for r in frames) == dict.fromkeys("CDEFGHI", 32)
            and len({r["file"] for r in frames}) == 224, "Incomplete or duplicate frames")
    for frame in frames:
        name = f"{frame['window']}-{int(frame['frame'])}.npz"
        path = trace / name
        require(name == frame["file"] and Path(name).name == name
                and not path.is_symlink() and digest(path) == frame["sha256"], "Changed trace")
        with np.load(path, allow_pickle=False) as payload:
            info, raw = json.loads(str(payload["info"])), payload["raw"]
        validate(info, raw, dict(frame, sha256=frame["final_sha256"]))
        require((info["window"], info["frame"]) == (frame["window"], int(frame["frame"])),
                "Wrong trace identity")
        check_projection(info, raw)
        targets = list(diagnose_frame(info, raw))
        require(len(targets) == int(frame["truth"]) and
                sum(r["result"] == "detected" for r, _, _ in targets) == int(frame["hits"]),
                "Changed assignment")
        for row, record, checks in targets:
            rows.append(row)
            detail.append(record)
            events.extend(checks)
    require(len(rows) == 80, "Unexpected annotation count")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        write(work / "targets.csv", rows)
        write(work / "checks.csv", events)
        write(work / "summary.csv", list(summarize(rows)))
        (work / "evidence.json").write_text(json.dumps(detail, allow_nan=False, indent=2))
        work.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    analyze(**vars(parser.parse_args()))
