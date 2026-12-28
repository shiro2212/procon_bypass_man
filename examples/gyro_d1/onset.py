"""BU113 horizontal onset, measured independently of Pi times and endpoints."""

import numpy as np


def detect(frames, width, trial):
    """Return the first confirmed C movement and the preceding receipt (s).

    Confirmation uses two later frames. The reported timestamp belongs to the
    original crossing frame, not the confirmation or the processing time.
    The prior receipt is a sampling reference, not a monitor or HDMI timestamp.
    """
    if (isinstance(trial, bool) or trial not in (1, 2, 9, 10, 11, 12)
            or not isinstance(width, (int, float)) or not np.isfinite(width) or width <= 0):
        raise ValueError("水平試験の番号または映像幅を確認してください。")
    if len(frames) < 12:
        raise ValueError("初動判定の映像が不足しています。")
    t, pts, received, x, y, q, drops = np.asarray(
        [(f.t, f.pts, f.received, f.x, f.y, f.quality, f.dropped) for f in frames],
        dtype=float).T
    base = t < -.03
    if (not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or base.sum() < 8 or t[0] > -.55 or np.ptp(t[base]) < .45):
        raise ValueError("合図前の映像または時刻が不十分です。")

    # The scene moves left for a rightward turn. Use only pre-cue
    # observations to choose a threshold, without looking at Pi data.
    sign = 1 if trial % 2 else -1
    dx = sign * (np.median(x[base]) - x)
    dy = y - np.median(y[base])
    scale = width / 1920.
    noise = np.percentile(np.abs(dx[base]), 90)
    threshold = max(.6, 1.2 * scale, 4 * noise)
    if not np.isfinite(noise) or noise > max(.35, .6 * scale):
        raise ValueError("合図前の水平の揺れが大きすぎます。")
    # Never skip a contrary step, early press, spike, or invalid transition
    # in search of a later, more convenient crossing.
    hits = np.flatnonzero(np.abs(dx) > threshold)
    if not hits.size:
        raise ValueError("水平の初動が確認できません。")
    i = int(hits[0])
    if t[i] <= 0 or t[i] > 1.5 or i + 2 >= len(t):
        raise ValueError("合図前の動き、初動の遅れ、または確認用の映像不足です。")
    stop = i + 3
    block = slice(None, stop)
    if (not np.isfinite([a[block] for a in (pts, received, x, y, q, drops)]).all()
            or np.any((q[block] < .5) | (q[block] > 1))
            or any(f.reason == "disagreement" or f.method == "lost" for f in frames[block])):
        raise ValueError("初動までの背景追跡が不確かです。")
    if (drops[0] < 0 or np.any(drops[block] != drops[0])
            or np.ptp(pts[block] - t[block]) > 1e-5):
        raise ValueError("初動までの映像欠落または時刻の不一致です。")

    dt = np.diff(pts[block])
    dr = np.diff(received[block])
    period = float(np.median(dt))
    # Different clock origins. Compare changes only. A stall followed by
    # a burst would otherwise disguise a delayed delivery as regular PTS.
    if (not .002 <= period <= .055 or np.any(np.abs(dt-period) > .4*period)
            or np.any(np.abs(dr-period) > .65*period)
            or np.ptp(received[block]-pts[block]) > .75*period):
        raise ValueError("初動までの映像時刻または受信間隔が不安定です。")
    if np.max(np.abs(dy[block])) > max(1., 2.*scale):
        raise ValueError("初動までに大きな縦移動があります。")
    if dx[i] < 0:
        raise ValueError("最初の水平移動の方向が逆です。")
    steps = np.diff(dx[i-1:stop])
    if np.min(steps) <= threshold/2 or np.max(steps) > .05*width:
        raise ValueError("最初の移動を同方向の連続3区間で確認できません。")

    return dict(received=float(received[i]), previous=float(received[i-1]),
                pts=float(pts[i]), threshold=float(threshold), delta=float(dx[i]))
