"""Offline analysis for --roll-log, manually annotated trials and 60 Hz tracks."""
import argparse
import bisect
import collections
import csv
import io
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import NamedTuple

EVENTS = "idle start play wait done abort reject select error".split()
MAX_WAIT_FRAMES = 10
# A deadline is served by the first report at or after it. A gap over
# 50 ms aborts playback, so the B anchor can slip by nearly 3 more frames.
MAX_SLIP_FRAMES = 3
PROBES = ["probe%d" % i for i in range(8, 13)] + ["ref_a", "ref_b", "ref_c"]
METRICS = ("b_f roll_f armor_f land_f release_f forward_60_du peak_lateral_du "
           "land_x_du land_y_du land_speed_du_f feel").split()
FIELDS = ["run", "pattern", "gp", "heading_deg", "outcome"] + METRICS + ["notes"]
GROUND = "run,frame,cap,v0,angle_deg,radius,x_du,y_du,split"
OUTCOMES = "roll jump miss abort reject".split()


def number(v):
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("non-finite value")
    return x


def summary(data):
    if not data:
        return None
    x = sorted(data)
    def pct(p):
        return x[math.ceil(len(x)*p)-1]
    return dict(n=len(x), mean=statistics.mean(x), median=statistics.median(x),
                p95=pct(.95), p99=pct(.99), minimum=x[0], maximum=x[-1])


class Sample(NamedTuple):
    now: int
    dt: int
    name: str
    index: int
    b: int
    event: str
    speed: float
    heading: float


def parse_line(line):
    # Only the trace prefix is recognized. Other stderr is never copied into results.
    t, dt, name, index, b, event, speed, heading, *xy = line.split("ROLL,", 1)[1].strip().split(",")
    r = Sample(int(t), int(dt), name, int(index), int(b), event, number(speed), number(heading))
    active = event in ("start", "play", "wait")
    if (event not in EVENTS or not name or r.b not in (0, 1) or len(xy) != 4
            or any(not 0 <= int(c) <= 4095 for c in xy)
            or not (-1 <= r.index < 180 + MAX_SLIP_FRAMES) or active != (r.index >= 0)
            or (event == "wait" and r.b)):
        raise ValueError("invalid ROLL line")
    return r


def sequence(ids, buttons, length=None):
    seen = set(ids)
    n = length if length is not None else max(ids, default=-1)+1
    skipped = [i for i in range(n) if i not in seen]
    return dict(indices=ids, b=[i+1 for i, b in enumerate(buttons) if b],
                duplicates=sum(i == j for i, j in zip(ids, ids[1:])), skipped=skipped)


def phases(samples, end_us, length=None, details=False):
    """Integrate uniform phase exactly between consecutive report-time residues."""
    # Integer ticks of 1/60 microsecond avoid floating point ties on a game sample.
    period = 1_000_000
    ticks = [60*(r.now-samples[0].now) for r in samples]
    end = 60*(end_us-samples[0].now)
    edges = sorted({0, period, end % period, *(t % period for t in ticks)})
    first_b, duplicates, skips, paths = collections.Counter(), 0, 0, []
    for lo, hi in zip(edges, edges[1:]):
        rows = [samples[bisect.bisect_right(ticks, t)-1] for t in range(lo, end, period)]
        seq = sequence([r.index for r in rows], [r.b for r in rows], length)
        mass = (hi-lo)/period
        key = str(seq["b"][0]) if seq["b"] else "none"
        first_b[key] += mass
        duplicates += mass * bool(seq["duplicates"])
        skips += mass * bool(seq["skipped"])
        if details:
            paths.append(dict(phase_us=[lo/60, hi/60], **seq))
    result = dict(first_b_frame=dict(first_b), missed_b=first_b["none"],
                  any_duplicate=duplicates, any_skip=skips)
    if details:
        result["intervals"] = paths
    return result


def delayed_length(rows, status, terminal, p, wait_angles, issues):
    """Check a held-Y session. The CSV index keeps running while the tail clock restarts."""
    start = rows[0]
    waiting = False
    anchor = None
    if wait_angles is not None and start.name not in wait_angles:
        issues.add("wait_not_configured")
    # PBM aborts an existing run before playing a report delayed by >50 ms.
    # The abort report itself can therefore have an arbitrarily long gap.
    if any(r.dt > 50_000 for r in rows[1:]) or (status == "done" and terminal.dt > 50_000):
        issues.add("playback_gap")
    for r in rows:
        if r.event == "wait":
            if anchor is not None or (p and not p["jump"] <= r.index < p["jump"] + MAX_WAIT_FRAMES):
                issues.add("invalid_wait")
            waiting = True
            continue
        if not waiting:
            if r.b or (p and r.index >= p["jump"]):
                issues.add("pattern_file_mismatch")
            continue
        if anchor is None:
            # Releasing Y, or reaching the deadline, sends B on that very report.
            if not r.b:
                issues.add("invalid_wait")
                continue
            anchor = r
            if p and r.index >= p["jump"] + MAX_WAIT_FRAMES + min(MAX_SLIP_FRAMES, p["hold"]):
                issues.add("invalid_wait")
        if p:
            offset = (r.now - anchor.now) * 60 // 1_000_000
            if offset >= len(p["angles"]) - p["jump"] or r.b != (offset < p["hold"]):
                issues.add("pattern_file_mismatch")
    if status != "done":
        return None  # An abort or truncated log can legitimately end inside the wait.
    if anchor is None:
        issues.add("missing_b_after_wait")
    elif p:
        tail = len(p["angles"]) - p["jump"]
        if (terminal.now - anchor.now) * 60 < tail * 1_000_000:
            issues.add("short_pattern")
        # Count the complete elapsed slots. Do not label a fractional trailing
        # slot as skipped when the last report predates that slot.
        return max(anchor.index + tail, rows[-1].index + 1)
    return None


def analyze(stream, details=False, patterns=None, wait_angles=None):
    trials, times, active, issues = [], [], [], set()
    events = collections.Counter()
    previous = None
    malformed = ignored = lost = orphan = 0

    def close(status, terminal=None):
        a = active[0]
        duration = terminal.now-a.now if terminal else None
        p = (patterns or {}).get(a.name)
        wait = next((r for r in active if r.event == "wait"), None)
        max_us = 3_050_000 + (MAX_SLIP_FRAMES * 1_000_000 // 60 if wait else 0)
        if duration is not None and not 0 < duration <= max_us:
            issues.add("invalid_duration")
        if any(r.name != a.name or r.index != (r.now-a.now)*60//1_000_000 for r in active):
            issues.add("index_or_pattern_mismatch")
        if patterns is not None and p is None:
            issues.add("unknown_pattern")
        if wait:
            length = delayed_length(active, status, terminal, p, wait_angles, issues)
        else:
            if p and status == "done" and duration*60 < 1_000_000*len(p["angles"]):
                issues.add("short_pattern")
            if any(r.index >= 180 for r in active) or (p and any(
                    r.index >= len(p["angles"]) or
                    r.b != (p["jump"] <= r.index < p["jump"] + p["hold"]) for r in active)):
                issues.add("pattern_file_mismatch")
            length = len(p["angles"]) if p and status == "done" else None
        seq = sequence([r.index for r in active], [r.b for r in active], length)
        sample = None
        if status == "done" and not issues:
            sample = phases(active, terminal.now, length, details)
        t = [r.now for r in active]
        if terminal:
            t.append(terminal.now)
        b_us = sum(y-x for x, y, r in zip(t, t[1:], active) if r.b)
        trials.append(dict(run=len(trials)+1, pattern=a.name, start_us=a.now,
                           status=status, issues=sorted(issues), speed_estimate=a.speed,
                           heading_deg=a.heading, duration_us=duration,
                           first_b_us=next((r.now-a.now for r in active if r.b), None),
                           b_us=b_us if terminal and not issues else None,
                           period_us=summary([r.dt for r in active[1:] if r.dt > 0]),
                           reports=seq, phase60=sample))
        active.clear()
        issues.clear()

    for line in stream:
        if "ROLL," not in line:
            ignored += 1
            continue
        try:
            r = parse_line(line)
        except (ValueError, IndexError):
            malformed += 1
            if active:
                issues.add("malformed")
            continue
        events[r.event] += 1
        if r.dt > 0:
            times.append(r.dt)
        if previous is not None and (r.now <= previous or r.now-previous != r.dt):
            lost += 1
            if active:
                issues.add("clock_or_log_gap")
        previous = r.now
        if active and r.event not in ("play", "wait", "done", "abort", "error"):
            close("truncated")
        if r.event == "start" or (active and r.event in ("play", "wait")):
            active.append(r)
        elif active:
            close(r.event, r)
        elif r.event in ("play", "wait", "done", "abort"):
            orphan += 1
    if active:
        close("truncated")
    if not events:
        raise ValueError("no valid ROLL records")
    return dict(events=dict(events), malformed=malformed, ignored=ignored, discontinuities=lost,
                orphan_rows=orphan, period_us=summary(times), over_1f=sum(t*60 > 1_000_000 for t in times),
                trials=trials)


def template(names, gp, repeat, seed, logged=None):
    out = io.StringIO()
    writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
    writer.writeheader()
    if logged is not None:
        for r in logged["trials"]:
            # PBM cannot tell whether a roll or a normal jump occurred.
            writer.writerow(dict(run=r["run"], pattern=r["pattern"], gp=gp,
                                 heading_deg=r["heading_deg"], notes="PBM "+r["status"]))
    else:
        rng = random.Random(seed)
        for block in range(repeat):
            order = list(names)
            rng.shuffle(order)
            for i, name in enumerate(order, 1):
                writer.writerow(dict(run=block*len(names)+i, pattern=name, gp=gp))
    return out.getvalue()


def proportion(hits, n):
    if not n:
        return None
    p, z = hits/n, 1.959963984540054
    center = p+z*z/(2*n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    denom = 1+z*z/n
    return dict(n=n, success=hits, rate=p,
                wilson95=[(center-half)/denom if hits else 0,
                          (center+half)/denom if hits < n else 1])


def summarize_trials(rows):
    counts = collections.Counter(r["outcome"] for r in rows)
    valid = sum(counts[k] for k in OUTCOMES[:3])
    # Never mix distances for ordinary jumps into trajectory summaries for rolls.
    metrics = {k: summary([number(r[k]) for r in rows if r["outcome"] == "roll" and r.get(k)])
               for k in METRICS}
    metrics["abs_land_y_du"] = summary([abs(number(r["land_y_du"])) for r in rows
                                         if r["outcome"] == "roll" and r.get("land_y_du")])
    return dict(counts=dict(counts), completed=proportion(counts["roll"], valid),
                all_recorded=proportion(counts["roll"], len(rows)), rolls=metrics)


def report(stream):
    grouped = collections.defaultdict(list)
    seen = set()
    empty = 0
    rows = csv.DictReader(stream)
    if not {"run", "pattern", "gp", "outcome"} <= set(rows.fieldnames or []):
        raise ValueError("missing required columns")
    for r in rows:
        key = r["run"]
        if not key or key in seen or not r["pattern"] or not r["gp"] or None in r:
            raise ValueError(f"row {rows.line_num}: missing field, extra column or duplicate run")
        seen.add(key)
        if r["outcome"] == "":
            empty += 1
            continue
        if r["outcome"] not in OUTCOMES:
            raise ValueError(f"row {rows.line_num}: invalid outcome")
        for k in METRICS:
            if r.get(k):
                number(r[k])
        grouped[(r["gp"], r["pattern"])].append(r)
    groups = {}
    for (gp, name), items in sorted(grouped.items()):
        groups.setdefault(gp, {})[name] = summarize_trials(items)
    comparison = {}
    for gp, group in groups.items():
        comparison[gp] = {k: group[k]["completed"] if k in group else None for k in PROBES}
    return dict(blank=empty, probes_by_gp=comparison, groups=groups)


def tracks(stream):
    """Rows are at 60 Hz, frame 1 is the first position *after* applying that input."""
    runs = {}
    rows = csv.DictReader(stream)
    if not set(GROUND.split(",")) <= set(rows.fieldnames or []):
        raise ValueError("missing ground columns")
    for r in rows:
        cap, v0, angle, radius, x, y = [number(r[k]) for k in
                                      ("cap", "v0", "angle_deg", "radius", "x_du", "y_du")]
        info = (r["split"], cap, v0)
        key = r["run"]
        base, data = runs.setdefault(key, (info, []))
        if (base != info or r["split"] not in ("train", "validation") or not key or
                int(r["frame"]) != len(data)+1 or not 0 <= radius <= 1 or
                not 0 < cap <= 5 or not 0 <= v0 <= cap or None in r):
            raise ValueError(f"row {rows.line_num}: invalid track (order, split, radius or speed)")
        data.append((angle, radius, complex(x, y)))
    return runs


def fit(stream):
    # Import lazily so the log and trial tools work with Python's standard library.
    from physics import move, polar, np
    runs = tracks(stream)
    train, validation = [], []
    for (split, cap, v0), data in runs.values():
        a, r, xy = zip(*data)
        dest = train if split == "train" else validation
        dest.append((cap, v0, polar(np.array(a), np.array(r)), np.array(xy)))
    if not train or not any(np.any(abs(u) < .15) for _, _, u, _ in train):
        raise ValueError("need training data with neutral intervals to identify deceleration")

    def residual(params, batch):
        follow, acc, dec, drag = params.T
        errors = []
        for cap, v0, inputs, target in batch:
            v, pos = v0+0j, 0j
            for u, y in zip(inputs, target):
                v = move(v, u, cap, follow, acc=acc, dec=dec, drag=drag)
                pos = pos + v
                errors.append(pos-y)
        e = np.stack(errors)
        return np.vstack((e.real, e.imag))

    low = np.array([0., .04, .04, 0.])
    scale = np.array([1., .14, .14, .04])
    # Finite-difference least squares, bounded line search and multiple initial mixes.
    def linearize(x):
        step = np.where(x > .9999, -1e-5, 1e-5)
        probes = np.vstack((x, x+np.diag(step)))
        e = residual(low+scale*probes, train)
        return e[:, 0], (e[:, 1:]-e[:, :1])/step

    def refine(mix):
        x = (np.array([mix, .10, .10, .001])-low)/scale
        for _ in range(26):
            e, jac = linearize(x)
            delta = np.linalg.lstsq(jac, -e, rcond=1e-8)[0]
            cand = np.clip(x+delta*(.5**np.arange(10))[:, None], 0, 1)
            loss = np.sum(residual(low+scale*cand, train)**2, axis=0)
            i = loss.argmin()
            if loss[i] >= np.dot(e, e)-1e-14:
                break
            x = cand[i]
        e, jac = linearize(x)
        return np.dot(e, e), x, jac

    loss, x, jac = min((refine(f) for f in (0., .5, 1.)), key=lambda pair: pair[0])
    condition = float(np.linalg.cond(jac))
    if np.linalg.matrix_rank(jac) < 4 or not math.isfinite(condition) or condition > 1e6:
        raise ValueError("underidentified fit: add turns, starts and neutral coasting")
    params = low+scale*x
    n = len(jac)//2
    val = None
    if validation:
        e = residual(params[None, :], validation)
        val = math.sqrt(np.sum(e*e)/(len(e)//2))
    return dict(zip(("follow", "acc", "dec", "drag"), map(float, params)),
                rmse_du=math.sqrt(loss/n), validation_rmse_du=val,
                n_frames=n, n_runs=len(train), validation_runs=len(validation),
                condition=condition, at_bounds=[k for k, y in zip(("follow","acc","dec","drag"), x)
                                               if y <= 1e-6 or y >= .999999])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("log", "report", "fit", "template"):
        p = subs.add_parser(name)
        p.add_argument("--out", type=Path, help="new output path, default stdout")
        if name != "template":
            p.add_argument("source", type=Path)
        if name == "log":
            p.add_argument("--details", action="store_true")
            p.add_argument("--patterns", type=Path, help="same roll_patterns.json as the logged PBM")
        if name == "template":
            option = p.add_mutually_exclusive_group()
            option.add_argument("--log", type=Path)
            option.add_argument("--names", nargs="+", default=PROBES)
            option.add_argument("--ground", action="store_true")
            p.add_argument("--gp", type=int, default=0)
            p.add_argument("--repeat", type=int, default=20)
            p.add_argument("--seed", type=int, default=1234)
    a = parser.parse_args()
    try:
        if a.action == "template":
            logged = None
            if a.log:
                with a.log.open(encoding="utf-8", errors="replace") as f:
                    logged = analyze(f)
            if a.repeat < 1:
                raise ValueError("repeat must be positive")
            content = GROUND+"\n" if a.ground else template(a.names, a.gp, a.repeat, a.seed, logged)
        else:
            with a.source.open(encoding="utf-8-sig", errors="replace", newline="") as f:
                if a.action == "log":
                    doc = json.loads(a.patterns.read_text()) if a.patterns else None
                    result = analyze(f, a.details, doc["patterns"] if doc else None,
                                     doc.get("wait_angles", {}) if doc else None)
                else:
                    result = (fit if a.action == "fit" else report)(f)
            content = json.dumps(result, indent=2, allow_nan=False)+"\n"
        if a.out:
            with a.out.open("x", encoding="utf-8", newline="") as f:
                f.write(content)
        else:
            sys.stdout.write(content)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
