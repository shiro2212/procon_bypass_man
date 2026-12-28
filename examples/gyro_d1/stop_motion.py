"""Offline timing of a single resolved horizontal burst in a D1 C window."""
import numpy as np


def measure_stop(frames, width, trial):
    """Return the first and last moving frame receipt times in Mac seconds.

    Count transitions between observed frames, never Pi packets. One transition
    is measurable if the previous view is stationary and the new position
    persists. A change back, second burst, or unknown boundary is ambiguous.
    Neither the command's timing nor its expected length is used here.
    """
    if (type(trial) is not int or trial not in (1, 2, 9, 10, 11, 12)
            or not isinstance(width, (int, float)) or not np.isfinite(width) or width <= 0):
        raise ValueError("水平試験の番号または映像幅を確認してください。")
    if len(frames) < 20:
        raise ValueError("停止判定の映像が不足しています。")
    t, pts, received, x, y, q, drops = np.asarray(
        [(f.t, f.pts, f.received, f.x, f.y, f.quality, f.dropped) for f in frames],
        dtype=float).T
    if (not np.isfinite([t, pts, received, drops]).all() or np.ptp(pts-t) > 1e-5
            or t[0] > -.55 or t[-1] < 2.40 or np.any(np.diff(t) <= 0)
            or np.any(np.diff(pts) <= 0) or np.any(np.diff(received) <= 0)
            or drops[0] < 0 or np.any(drops != drops[0])):
        raise ValueError("映像時刻・受信時刻の異常、映像の欠落または長さ不足です。")
    good = np.isfinite([x, y, q]).all(axis=0) & (q >= .5) & (q <= 1)
    good &= np.asarray([f.reason != "disagreement" and f.method != "lost" for f in frames])
    base = t < -.03
    tail = (t >= 1.95) & good
    if (not good[base].all() or base.sum() < 8 or np.ptp(t[base]) < .45
            or tail.sum() < 8 or np.ptp(t[tail]) < .30 or t[tail][-1] < 2.40):
        raise ValueError("合図前または終盤の追跡が不足しています。")

    # Match D1's original baseline and endpoint. A turn to the right
    # moves the measured background to the left.
    scale = width / 1920.
    dx = (1 if trial % 2 else -1) * (np.median(x[base]) - x)
    dy = y - np.median(y[base])
    noise = np.percentile(np.abs(dx[base]), 90)
    floor = max(.6, 1.2*scale, 4*noise)
    if noise > max(.35, .6*scale):
        raise ValueError("合図前の水平の揺れが大きすぎます。")
    hits = np.flatnonzero(good & (np.abs(dx) > floor))
    if not hits.size:
        raise ValueError("水平の動きが確認できません。")
    first = int(hits[0])
    if t[first] <= 0 or t[first] > 1.50 or dx[first] < 0:
        raise ValueError("合図前の移動、初動の遅れ、または逆方向への移動です。")
    end = first
    while end+1 < len(t) and good[end+1] and dx[end+1]-dx[end] > floor:
        end += 1
    # Keep a full, continuous stationary stretch after the last moving
    # frame. Do not advance the timestamp to its confirming observation.
    stable = int(np.searchsorted(pts, pts[end]+.10))
    if (stable >= len(t) or stable-end < 3 or pts[end]-pts[first-1] > .25
            or not good[:stable+1].all()):
        raise ValueError("初動から停止直後までの連続した追跡を確認できません。")
    dt, dr = np.diff(pts[:stable+1]), np.diff(received[:stable+1])
    period = float(np.median(dt))
    if (not .002 <= period <= .055 or np.any(np.abs(dt-period) > .4*period)
            or np.any(np.abs(dr-period) > .65*period)
            or np.ptp(received[:stable+1]-pts[:stable+1]) > .75*period):
        raise ValueError("停止直後までの映像時刻または受信間隔が不安定です。")

    steps = np.diff(dx[first-1:end+1])
    if (min(steps) <= floor or max(steps) > .01*width
            or np.max(np.abs(steps / np.median(steps)-1)) > .40):
        raise ValueError("水平の移動区間を連続した一定方向の動きと確認できません。")
    if np.max(np.abs(dy[good])) > max(1., 2.*scale):
        raise ValueError("縦方向の移動が大きすぎます。")
    if np.max(np.abs(dx[end:stable+1]-dx[end])) > floor:
        raise ValueError("移動直後の位置が安定しません。")

    # A later isolated rejected fit need not erase a clean stop. Reject
    # extended blind intervals and any competing motion in the visible tail.
    rest = good & (t >= t[end])
    endpoint = float(np.median(dx[tail]))
    if (np.max(np.diff(pts[rest])) > 2.4*period or endpoint <= floor
            or np.max(np.abs(np.diff(dx[rest]))) > floor
            or np.max(np.abs(dx[rest]-dx[end])) > max(floor, .08*dx[end])
            or np.percentile(np.abs(dx[tail]-endpoint),90) > floor):
        raise ValueError("停止後の映像欠落、再移動または終点の変動があります。")
    return dict(onset=float(received[first]), last=float(received[end]),
                steps=end-first+1, endpoint=endpoint, tail=endpoint-float(dx[end]),
                path=[(float(a),float(b)) for a,b in zip(received[good],dx[good])])
