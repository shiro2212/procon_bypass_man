"""Image-relative diagnostics and a balanced, fixed three-report screen."""
from statistics import median

import numpy as np

IDS = tuple(f"R{i:02d}" for i in range(1, 21))
ORDER = (0, 20, -20, -20, 20, 0, -20, 20, 20, -20,
         0, -20, 20, 20, -20, 0, 20, -20, -20, 20)
LIMITS = (3,)*20
FIELDS = ("early_peak", "max_step", "peak_minus_end")


def scan(row):
    """Describe a peak even when the final displacement is small.

    Positions are aligned with the requested direction. For zero controls,
    use absolute values. Never bridge a missing sample in the early window.
    """
    empty = dict.fromkeys(FIELDS)
    if row["reason"] or row["move"] is None or not np.isfinite(row["move"]):
        return empty
    points = np.asarray(row["trace"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 10:
        return empty
    t, x = points.T
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        return empty
    first = int(np.searchsorted(t, 0.))
    last = int(np.searchsorted(t, 1.5, side="right"))
    if not first or last <= first+2:
        return empty
    step = np.median(np.diff(t))
    if (not .002 <= step <= .055 or t[last-1] < 1.5-1.6*step
            or not np.isfinite(x[first-1:last]).all()
            or max(np.diff(t[first-1:last])) > 1.6*step):
        return empty
    y, dx = x[first:last], np.diff(x[first-1:last])
    sign = np.sign(row["command"])
    if not sign:
        return dict(early_peak=float(max(abs(y))), max_step=float(max(abs(dx))), peak_minus_end=None)
    peak = float(max(sign*y))
    return dict(early_peak=peak, max_step=float(max(sign*dx)),
                peak_minus_end=float(peak-sign*row["move"]))


def diagnostics(rows, width, bound):
    """Exploratory motion evidence, independent of the endpoint test."""
    if bound is None:
        return []
    valid = [(r, scan(r)) for r in rows if not r["reason"]]
    controls = [s["max_step"] for r,s in valid if not r["command"] and s["max_step"] is not None]
    if len(controls) < 3:
        return ["初期の映像が連続した対照が3回未満のため、隣接フレームの比較は保留。"]
    step_bound = max(.40*width/1920., 2*max(controls))
    active = [(r,s) for r,s in valid if r["command"] and s["max_step"] is not None]
    if not active:
        return ["初期の映像が連続した補正試行なし。"]
    hits = [(r,s) for r,s in active if s["max_step"] > step_bound]
    small = [r["id"] for r,s in hits if abs(r["move"]) <= bound]
    out = [f"参考　合図後1.5秒以内に指定方向へ隣接フレームで{step_bound:.2f}pxを超えた試行 "
           f"{len(hits)}/{len(active)}（比較可能な補正試行）。USBの受理数や遅延は推定しません。"]
    if small:
        out.append("途中で動きが見られ、終点は判定幅内　" + "、".join(small))
    return out


def summarize(rows, bound, width, matched):
    lines = ["強度20・3件固定。左右各8回と補正なし4回。終点は指定方向を正とします。"]
    for sign, label in ((1,"右"),(-1,"左")):
        group = [r for r in rows if sign*r["command"] > 0 and not r["reason"]]
        if not group:
            lines.append(f"{label}　有効 0/8　保留")
            continue
        y = [sign*r["move"] for r in group]
        parts = [f"{label}　有効 {len(y)}/8"]
        if bound is not None:
            parts.append(f"指定方向に判定幅超 {sum(x>bound for x in y)}/{len(y)}")
        if bound is not None and bound < 1.:
            parts.append(f"終点1〜2px {sum(1.<=x<=2. for x in y)}/{len(y)}")
        else:
            parts.append("1〜2pxの評価保留")
        parts.append(f"中央値 {median(y):+.2f}px（{min(y):+.2f}〜{max(y):+.2f}）")
        if matched:
            times = [r["duration_ms"] for r in group]
            parts.append(f"Pi受信時刻差 {min(times)}〜{max(times)}ms")
        lines.append("　".join(parts))
    lines.append("判定幅内の値だけでは無反応かどうか分かりません。")
    return lines
