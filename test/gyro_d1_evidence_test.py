"""Synthetic PTS and tracking observations. No device, game data or file access."""
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from evidence import evidence


@dataclass
class Sample:
    t: float
    x: float
    y: float = -4.5
    quality: float = .8
    dropped: int = 3


def ramp(sign=1):
    # Six increments of 3px at 50 Hz and a nonzero reference offset.
    return [Sample(i / 50, 7.25 - sign * 3 * min(max(i - 15, 0), 6))
            for i in range(-40, 126)]


def lose(samples, select):
    for frame in samples:
        if select(frame.t):
            frame.quality = .49
            frame.x = frame.y = 0


def verify():
    for sign in (1, -1):
        frames = ramp(sign)
        lose(frames, lambda t: t == .36 or 1.05 < t < 1.40)
        frames[-1].dropped += 1
        report = evidence(frames, 1280)
        assert f"暫定 水平移動 {sign * 18:+.2f}px" in report, report
        assert f"初動参考 {sign * 150:+d}px/s（6点）" in report, report
        assert "追跡途切れ" in report and "取得途切れ" in report
        assert "終28/28" in report

    # Neither the velocity nor the endpoint uses frame count as elapsed time.
    report = evidence([f for f in ramp() if f.t != .36], 1280)
    assert "+150px/s" in report and "取得途切れ" in report
    frames = ramp()
    lose(frames, lambda t: t >= .40)
    report = evidence(frames, 1280)
    assert "欠測" in report and "+150px/s" in report and "終0/28" in report
    assert "+0.00px" not in report and "+18.00px" not in report

    # Two steps, an interrupted onset or a wildly varying slope provide
    # insufficient speed information, even with a clean final plateau.
    for selection in (lambda t: .34 < t < .7, lambda t: .32 <= t < .4):
        frames = ramp()
        lose(frames, selection)
        report = evidence(frames, 1280)
        assert "+18.00px" in report and "初動" not in report, report
    frames = ramp()
    next(f for f in frames if f.t == .34).x += 1.8
    assert "初動" not in evidence(frames, 1280)

    # Sparse but separated tail observations are admissible. A short
    # burst, too few points, and a plateau ending early are not.
    frames = ramp()
    keep = {98, 99, 106, 107, 114, 115, 122, 123}
    lose(frames, lambda t: t >= 1.95 and round(t * 50) not in keep)
    report = evidence(frames, 1280)
    assert "終8/28" in report and "+18.00px" in report, report
    frames[-3].quality = 0
    assert "欠測" in evidence(frames, 1280)
    for selection in (lambda t: 1.95 <= t < 2.28, lambda t: t > 2.32,
                      lambda t: .75 <= t <= 1.8, lambda t: t < -.2):
        frames = ramp()
        lose(frames, selection)
        assert "欠測" in evidence(frames, 1280)

    # Reject a moving baseline, conflicting plateaus, excessive vertical
    # travel, late jitter, low quality, unobservable motion and bad times.
    for problem in ("pre", "middle", "vertical", "jitter", "quality", "no_move", "bad_time"):
        frames = ramp()
        for i, f in enumerate(frames):
            if problem == "pre" and f.t < 0:
                f.x += 10 * f.t
            if problem == "middle" and .8 <= f.t < 1.8:
                f.x += 7
            if problem == "vertical" and f.t > .5:
                f.y -= 12
            if problem == "jitter" and f.t > 2:
                f.x += 5 * (-1)**i
            if problem == "quality":
                f.quality = float("nan")
            if problem == "no_move":
                f.x = 0
            if problem == "bad_time" and i == 50:
                f.t = frames[i-1].t
        report = evidence(frames, 1280)
        assert "欠測" in report and "+0.00px" not in report, (problem, report)
        if problem == "pre":
            assert "初動" not in report
    assert "欠測" in evidence([], 1280)
    assert "欠測" in evidence(ramp(), 0)
    print("D1 provisional endpoints, PTS-based initial speeds and missing evidence checks passed")


if __name__ == "__main__":
    verify()
