"""Image motion from consecutive D1 observations. No input timing inference."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Motion:
    steps: int
    duration_ms: float
    speed: float
    per_step: float
    settle_delta: float


def initial_segment(t, x, y, period, floor):
    # Require an observed stationary anchor and at least three same-sign
    # intervals. Allow one skipped frame, using actual PTS throughout.
    moving = np.flatnonzero(np.abs(x) > floor)
    if not moving.size or moving[0] == 0:
        return None
    start = moving[0] - 1
    gap = min(.075, 2.25 * period)
    if t[0] > gap or t[start] > 1.5 or np.any(np.diff(t[:start + 2]) > gap):
        return None
    sign = np.sign(x[start + 1])
    end = start
    while end + 1 < len(t) and t[end + 1] - t[start] <= .20:
        if (t[end + 1] - t[end] > gap or
                sign * (x[end + 1] - x[end]) <= floor):
            break
        end += 1
    if end - start < 3 or t[end] - t[start] < .04:
        return None
    u, v, w = (a[start:end + 1] for a in (t, x, y))
    if np.ptp(w) > max(floor, .25 * np.ptp(v)):
        return None
    # Theil-Sen slope of observed points, never a per-frame displacement.
    i, j = np.triu_indices(len(u), 1)
    slope = np.median((v[j] - v[i]) / (u[j] - u[i]))
    if np.any(np.abs(np.diff(v) / np.diff(u) - slope) > .30 * abs(slope)):
        return None
    return start, end, float(slope)


def motion(frames, width):
    """Measure a single horizontal burst in an otherwise accepted D1 trial.

    Steps are observed image transitions, never a count of USB reports. The
    span runs from the last still point to the end of the fast movement.
    """
    if not frames or not np.isfinite(width) or width <= 0:
        return None
    t, pts, x, y, q, drops = np.array(
        [(f.t, getattr(f, "pts", f.t), f.x, f.y, f.quality, f.dropped)
         for f in frames], dtype=float).T
    if (len(t) < 2 or not np.isfinite([t, pts, drops]).all() or
            t[0] > -.55 or t[-1] < 2.40 or np.any(drops != drops[0]) or
            np.ptp(pts - t) > 1e-5 or
            any(getattr(f, "reason", "") == "disagreement" for f in frames)):
        return None
    dt = np.diff(pts)
    period = np.median(dt)
    if not .002 <= period <= .055 or np.any(np.abs(dt - period) > .4 * period):
        return None
    good = np.isfinite([x, y, q]).all(axis=0) & (q >= .5) & (q <= 1)
    base, tail = good & (t < -.03), good & (t >= 1.95)
    if (good.mean() < .80 or base.sum() < 8 or tail.sum() < 8 or
            np.ptp(t[base]) < .45 or np.ptp(t[tail]) < .30 or t[tail][-1] < 2.40):
        return None
    x, y = np.median(x[base]) - x, y - np.median(y[base])
    noise = np.percentile(np.hypot(x[base], y[base]), 90)
    scale = width / 1920.
    floor = max(.60, 1.2 * scale, 4 * noise)
    if noise > max(.75, 1.5 * scale) or np.hypot(x[t < 0][-1], y[t < 0][-1]) > floor:
        return None

    post = np.flatnonzero(good & (t >= 0))
    burst = initial_segment(t[post], x[post], y[post], period, floor)
    if burst is None:
        return None
    start, end, speed = burst
    a, b = post[start], post[end]
    # Provisional speed can tolerate a skipped observation. Counting steps
    # requires continuous tracking up to and including the first still frames.
    if (not good[np.searchsorted(t, 0) - 1:b + 3].all() or b + 2 >= len(t) or
            np.any(np.abs(np.diff(x[b:b + 3])) > floor)):
        return None
    span = x[b] - x[a]
    tx, ty = np.median(x[tail]), np.median(y[tail])
    residual = np.hypot(x[tail] - tx, y[tail] - ty)
    # Reject an unobserved continuation, a reversal or a second movement.
    settled = good & (t >= t[b])
    if (abs(ty) > max(floor, .25 * abs(span)) or
            np.percentile(residual, 90) > max(floor, .08 * abs(span)) or
            np.max(np.abs(x[settled] - x[b])) > max(1.5 * floor, .10 * abs(span))):
        return None
    steps = int(b - a)
    return Motion(steps, float((pts[b] - pts[a]) * 1000), speed,
                  float(span / steps), float(tx - x[b]))
