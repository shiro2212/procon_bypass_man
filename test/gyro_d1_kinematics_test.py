"""Synthetic image observations only. No controller or capture hardware."""
from dataclasses import dataclass
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from evidence import evidence
from kinematics import Motion, motion


@dataclass
class Sample:
    t: float
    pts: float
    x: float
    y: float = 2.5
    quality: float = .8
    dropped: int = 4
    reason: str = "ok"


def series(sign=1, steps=7):
    # Nonzero baseline, deliberately irregular timing and a slow residual.
    samples = []
    for i in range(-40, 126):
        j = min(steps, max(0, i - 20))
        t = i / 50 + j * .001
        residual = .5 * min(1, max(0, (i - 20 - steps) / 15))
        samples.append(Sample(t, 321 + t, 6 - sign * (j * 4.2 - residual)))
    return samples


def verify():
    for sign in (-1, 1):
        frames = series(sign)
        result = motion(frames, 1280)
        assert isinstance(result, Motion) and result.steps == 7
        assert isclose(result.duration_ms, 147)
        assert isclose(result.speed, 200 * sign)
        assert isclose(result.per_step, 4.2 * sign)
        assert isclose(result.settle_delta, -.5 * sign, abs_tol=1e-8)
        assert f"{result.speed:+.0f}px/s" in evidence(frames, 1280, speed_only=True)

    # A skipped point need not invalidate provisional speed, but makes
    # transition count and measured duration ambiguous.
    for i in range(60, 69):
        frames = series()
        frames[i].quality = .49
        assert motion(frames, 1280) is None
        if i == 64:
            assert "+200px/s" in evidence(frames, 1280, speed_only=True)
        del frames[i]
        assert motion(frames, 1280) is None

    for problem in ("duplicate", "bad_pts", "nonfinite", "disagreement", "drops", "noise",
                    "tilt", "spike", "reversal", "second", "residual", "short_tail"):
        frames = series()
        if problem == "duplicate":
            frames[64] = frames[63]
        elif problem == "bad_pts":
            frames[64].pts += .003
        elif problem == "nonfinite":
            frames[65].x = float("nan")
        elif problem == "disagreement":
            frames[-2].reason = "disagreement"
        elif problem == "drops":
            frames[-1].dropped += 1
        elif problem == "noise":
            for f in frames[:35:2]:
                f.x += 6
        elif problem == "tilt":
            frames[64].y += 12
        elif problem == "spike":
            frames[63].x += 2.5
        elif problem == "reversal":
            frames[68].x += 5
        elif problem == "second":
            for f in frames[95:102]:
                f.x += 8
        elif problem == "residual":
            for f in frames[-30::2]:
                f.x += 5
        elif problem == "short_tail":
            frames = frames[:-12]
        assert motion(frames, 1280) is None, problem

    assert motion([], 1280) is None
    assert motion(series(), 0) is None
    assert motion(series(steps=2), 1280) is None
    assert motion(series(steps=0), 1280) is None
    print("D1 observed steps, PTS, robust speed, residual and discontinuity checks passed")


if __name__ == "__main__":
    verify()
