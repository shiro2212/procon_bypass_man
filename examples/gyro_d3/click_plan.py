"""Translate a stationary 1080p balloon center into a bounded D2 target.

All offsets are from (960, 540), right/down positive. This module never
opens a camera or a connection. The model is used for rounding only.
"""
from itertools import product
from math import ceil, floor, hypot, isfinite
from numbers import Real
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gyro_d2"))
from point_control import EVAL_END, RADIUS, Sample, Shot, metrics
from point_diagnostics import diagnose
from point_model import PROFILES, plan, predict


def _offset(value):
    if isinstance(value, Real) and not isinstance(value, bool) and -60 <= value <= 60:
        number = float(value)
        if isfinite(number):
            return number
    raise ValueError("中心が試験範囲外か、座標が不正です。")


def _choices(value):
    # No motion on a near-centered axis. Never turn a sub-threshold
    # component into a full minimum pulse just to make it selectable.
    if abs(value) <= RADIUS-1:
        return (0,)
    return tuple(dict.fromkeys((round(value), floor(value), ceil(value))))


def click_target(dx, dy, profile="precision"):
    """Return an integer D2 target, None for no action, or raise ValueError.

    Compare nearest neighbors *after* count/strength quantization. Preserve
    the report counts of a normally rounded legal D2 target on both axes.
    Reject out-of-bounds centers before rounding, including subpixel excess.
    """
    x, y = _offset(dx), _offset(dy)
    if not -38 <= y <= 33 or profile not in PROFILES:
        raise ValueError("縦は上38px・下33pxまでです。試験モードも確認してください。")
    if hypot(x, y) <= RADIUS:
        return None
    xs, ys = _choices(x), _choices(y)
    best = xs[0], ys[0]
    if best == (0, 0):
        raise ValueError("対角のずれが5pxを超え、どちらの軸も最小入力に届きません。")
    baseline = plan(*best, profile=profile)
    error = float("inf")
    for target in product(xs, ys):
        try:
            command = plan(*target, profile=profile)
        except ValueError:
            continue
        if command[::2] != baseline[::2]:
            continue
        px, py = predict(*command)
        dist = hypot(px-x, py-y)
        if dist < error:
            best, error = target, dist
    if error > RADIUS:
        raise ValueError("初回入力の予測位置が中心から5pxを超えます。")
    return best


def center_score(record, dx, dy):
    """Rescore a clean D2 trace against the original *detected* center.

    The original integer target determines every decision and pulse. Only
    the metric uses the unrounded offset. This remains a background-based
    estimate, independent of any post-shot detection of the balloon.
    """
    diagnostic = diagnose(record)
    if not diagnostic["valid"] or diagnostic["verdict"] not in ("INSIDE", "OUTSIDE"):
        raise ValueError("中断・参考・未確認の試行は中心誤差を採点できません。")
    target = click_target(dx, dy, diagnostic["profile"])
    if target is None or target != diagnostic["target"]:
        raise ValueError("検出中心とD2の目標が一致しません。")
    shot = Shot(target, diagnostic["trial"], diagnostic["profile"])
    for frame, status, now, _, _ in record["rows"]:
        shot.update(Sample(*frame), status, now)
    trace = [(f.received-shot.first, *shot.position(f)) for f in shot.frames
             if 0 <= f.received-shot.first <= EVAL_END]
    return metrics((float(dx), float(dy)), trace)
