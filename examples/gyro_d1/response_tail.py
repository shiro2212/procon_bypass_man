"""Split an accepted horizontal response at an image-relative time, offline."""
from dataclasses import dataclass
from statistics import median

import numpy as np


@dataclass(frozen=True)
class Response:
    crossing: float  # relative to the prompt, never a USB timestamp
    early: float     # positive in the requested direction
    extra: float     # difference from the same trial's endpoint


def split_response(row, bound):
    """Require a sustained first crossing and a continuous measured interval.

    The 180 ms offset is a descriptive screen landmark. No controller and
    capture clock correspondence is assumed. Reject gaps rather than finding
    a later crossing or extrapolating through a missing frame.
    """
    if (row["reason"] or not row["command"] or bound is None or not np.isfinite(bound)
            or bound <= 0 or row["move"] is None or not np.isfinite(row["move"])):
        return None
    sign = 1 if row["command"] > 0 else -1
    end = sign * row["move"]
    if end <= bound or len(row["trace"]) < 6:
        return None
    t, x = np.asarray(row["trace"], dtype=float).T
    x = sign * x
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return None
    start = int(np.searchsorted(t, 0.))
    period = float(np.median(np.diff(t)))
    hits = np.flatnonzero((t >= 0) & (np.abs(x) > bound))
    if not hits.size or not start or not .002 <= period <= .055:
        return None
    i = int(hits[0])
    target = t[i] + .180
    j = int(np.searchsorted(t, target))
    if (i == start or j >= len(t) or target >= 1.95 or
            np.any(x[i:i+3] <= bound) or abs(x[start-1]) > bound or
            not np.isfinite(x[start-1:j+1]).all() or
            np.max(np.diff(t[start-1:j+1])) > 1.6 * period):
        return None
    early = float(np.interp(target, t[j-1:j+1], x[j-1:j+1]))
    return Response(float(t[i]), early, end-early)


def response_lines(rows, bound, levels):
    if bound is None:
        return []
    lines = []
    for level in levels:
        group = [r for r in rows if abs(r["command"]) == level and not r["reason"]]
        stats = [s for r in group if (s := split_response(r, bound)) is not None]
        if not stats:
            continue
        early = median(s.early for s in stats)
        extra = median(s.extra for s in stats)
        lines.append(f"強度 {level}　分割可能 {len(stats)}/{len(group)}　"
                     f"映像上の初期変位 {early:.2f}px　終点までの追加変位 {extra:+.2f}px")
    if lines:
        lines.insert(0, "参考　指定方向に判定幅を超えた最初の映像から180ms後で区切り、"
                     "試行ごとの差を集計。各列は中央値。Piの入力終了時刻や遅延は未計測です。")
    return lines
