"""Provisional D1 observations only. Never fill a gap or extrapolate an endpoint."""

import numpy as np


def _spread(t, span):
    # Avoid treating one burst of observations as a settled position.
    return (t.size >= 8 and t[-1] - t[0] >= span and
            np.unique(np.floor((t - t[0]) / .1)).size >= 3)


def _center(x, y):
    u, v = np.median(x), np.median(y)
    return u, v, np.percentile(np.hypot(x - u, y - v), 90)


def _settled(t, x, y, middle, tail, scale, floor):
    if not _spread(t[tail], .30) or t[tail][-1] < 2.40:
        return "欠測（終盤不足）"
    if not _spread(t[middle], .30):
        return "欠測（中盤不足）"
    mx, my, mr = _center(x[middle], y[middle])
    tx, ty, tr = _center(x[tail], y[tail])
    if abs(tx) <= floor:
        return "欠測（変化が小さい）"
    if max(abs(ty), abs(my)) > max(2 * scale, .25 * abs(tx)):
        return "欠測（縦方向の動き）"
    if (max(mr, tr) > max(1.5 * scale, .15 * abs(tx)) or
            np.hypot(mx - tx, my - ty) > max(1.5 * scale, .08 * abs(tx))):
        return "欠測（中盤・終盤が不安定）"
    return f"{tx:+.2f}px"


def _initial(t, x, y, period, floor):
    # Require an observed stationary anchor and at least three same-sign
    # intervals. Allow one skipped frame, using actual PTS throughout.
    moving = np.flatnonzero(np.abs(x) > floor)
    if not moving.size or moving[0] == 0:
        return ""
    start = moving[0] - 1
    gap = min(.075, 2.25 * period)
    if t[0] > gap or t[start] > 1.5 or np.any(np.diff(t[:start + 2]) > gap):
        return ""
    sign = np.sign(x[start + 1])
    end = start
    while end + 1 < len(t) and t[end + 1] - t[start] <= .20:
        if (t[end + 1] - t[end] > gap or
                sign * (x[end + 1] - x[end]) <= floor):
            break
        end += 1
    if end - start < 3 or t[end] - t[start] < .04:
        return ""
    u, v, w = (a[start:end + 1] for a in (t, x, y))
    if np.ptp(w) > max(floor, .25 * np.ptp(v)):
        return ""
    # Theil-Sen slope of observed points, never a per-frame displacement.
    i, j = np.triu_indices(len(u), 1)
    slope = np.median((v[j] - v[i]) / (u[j] - u[i]))
    if np.any(np.abs(np.diff(v) / np.diff(u) - slope) > .30 * abs(slope)):
        return ""
    return f"  初動参考 {slope:+.0f}px/s（{len(u)}点）"


def evidence(frames, width, *, speed_only=False):
    """Return one descriptive line. Independent of the full-trajectory verdict."""
    if not frames:
        return "暫定 水平移動 欠測（映像なし）"
    t, x, y, q, drops = np.array(
        [(f.t, f.x, f.y, f.quality, f.dropped) for f in frames], dtype=float).T
    dt = np.diff(t)
    if (not np.isfinite(width) or width <= 0 or not dt.size or
            not np.isfinite(t).all() or np.any(dt <= 0)):
        return "暫定 水平移動 欠測（時刻・画幅不正）"
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(q) & (q >= .5) & (q <= 1)
    windows = (t < -.03, (.85 <= t) & (t < 1.75), (1.95 <= t) & (t <= 2.55))
    base, middle, tail = (good & mask for mask in windows)
    counts = " ".join(f"{name}{np.count_nonzero(mask & good)}/{mask.sum()}"
                      for name, mask in zip(("前", "中", "終"), windows))
    period = np.median(dt)
    if not good.all():
        counts += f"  追跡途切れ{np.count_nonzero(~good)}枚"
    if np.any(dt > 1.75 * period) or np.any(drops != drops[0]):
        counts += "  取得途切れ"

    velocity = ""
    result = "欠測（合図前の静止不足）"
    if (_spread(t[base], .45) and t[base][-1] >= -.10 and
            base.sum() >= .80 * windows[0].sum() and np.diff(t[base]).max() <= .10):
        bx, by, noise = _center(x[base], y[base])
        scale = width / 1920.
        floor = max(.60, 1.2 * scale, 4 * noise)
        before = good & (t < 0)
        if (noise <= max(.75, 1.5 * scale) and
                np.hypot(bx - x[before][-1], y[before][-1] - by) <= floor):
            # A positive camera turn shifts the background to the left.
            x, y = bx - x, y - by
            result = _settled(t, x, y, middle, tail, scale, floor)
            post = good & (t >= 0)
            velocity = _initial(t[post], x[post], y[post], period, floor)
    if speed_only:
        return velocity.strip()
    return f"暫定 水平移動 {result}  有効枚数 {counts}{velocity}"
