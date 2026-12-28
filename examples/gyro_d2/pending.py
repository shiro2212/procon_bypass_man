"""D2 horizontal single-pulse estimates, offline only. No device or network I/O."""
from dataclasses import dataclass
import math
from statistics import median


@dataclass(frozen=True)
class Calibration:
    px_per_count_s: float
    first_s: float
    period_s: float

    def __post_init__(self):
        if not (0 < self.px_per_count_s < 10 and .04 < self.first_s < .25
                and .015 < self.period_s < .0185):
            raise ValueError("校正値が水平60fps試験の範囲外です。")


@dataclass(frozen=True)
class Snapshot:
    # All times here use the Mac monotonic clock. No endpoint or future frame.
    start_s: float
    stop_s: float
    received_s: float
    now_s: float
    visible_px: float  # signed, right positive
    strength: int      # signed in view coordinates, not raw GZ


def estimate(cal, snap):
    """Predict remaining displacement once per snapshot. All outputs signed."""
    s = snap
    duration = s.stop_s - s.start_s
    if (not all(math.isfinite(x) for x in (s.start_s, s.stop_s, s.received_s,
                                           s.now_s, s.visible_px))
            or not 0 < duration <= .21 or not 0 <= s.now_s - s.stop_s <= .16
            or not 0 <= s.now_s - s.received_s <= 1.65 * cal.period_s
            or abs(s.strength) not in (160, 240)):
        raise ValueError("指令または映像時刻が範囲外です。")
    sign = 1 if s.strength > 0 else -1
    if s.visible_px * sign < -1.2:
        raise ValueError("指令と逆に動いています。")
    # Extrapolate a ramp whose first observed step is one period of motion.
    # No physical meaning is assigned to its intercept.
    velocity = cal.px_per_count_s * s.strength
    represented = s.received_s - (cal.first_s - cal.period_s)
    seconds_left = min(duration, max(0., s.stop_s - represented))
    return {
        "visible": 0.,
        "duration": sign * max(0., sign * (velocity * duration - s.visible_px)),
        "delay": velocity * seconds_left,
    }


def observed(frames, lo, hi, period):
    """Use only frames already delivered. Reject an uncertain receipt boundary."""
    if not math.isfinite(lo) or not math.isfinite(hi) or not 0 <= hi-lo <= .004:
        raise ValueError("時計の不確かさが大きすぎます。")
    seen = []
    for f in frames:
        if f.received > hi:
            break
        if f.received > lo:
            raise ValueError("時計の幅に映像の受信が重なりました。")
        if (f.method == "lost" or f.reason == "disagreement" or not .5 <= f.quality <= 1
                or not all(map(math.isfinite, (f.x, f.y, f.received, f.pts, f.t)))
                or f.dropped != 0):
            raise ValueError("追跡不良または取得破棄があります。")
        if seen and (not .35*period < f.received-seen[-1].received < 1.65*period
                     or not .6*period < f.pts-seen[-1].pts < 1.4*period):
            raise ValueError("フレーム間隔が不連続です。")
        seen.append(f)
    base = [f for f in seen if f.t < -.03]
    if (len(base) < 8 or base[-1].t-base[0].t < .45 or hi-seen[-1].received > 1.65*period):
        raise ValueError("映像が古いか静止基準が不足しています。")
    x, y = median(f.x for f in base), median(f.y for f in base)
    if max(abs(f.x-x) for f in base)>1.2 or max(abs(f.y-y) for f in seen)>2:
        raise ValueError("静止または水平の条件外です。")
    return seen[-1].received, x - seen[-1].x
