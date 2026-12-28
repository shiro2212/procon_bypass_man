"""End-to-end synthetic six-cue run. No capture card, files or game data required."""
import csv
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from measure import Frame, assess, run, ORDER, group_summary, Reading
from tracking import Tracker
from adaptive import AdaptiveTracker
from review import review


class Simulator:
    """Source with a static center overlay and a different synthetic wall for each test."""
    def __init__(self, motion, hz=30):
        self.motion = motion
        self.dt = 1.0 / hz
        self.n = self.dropped = 0
        self.cues, self.messages = [], []
        self.images = {}
        rng = np.random.default_rng(853)
        self.wall = cv2.GaussianBlur(rng.integers(0, 255, (720, 1450), dtype=np.uint8), (5, 5), .9)
        for j in range(38):
            x, y = rng.integers([0, 0], [1450, 720])
            cv2.rectangle(self.wall, (x, y), (x + 36, y + 45), int(rng.integers(20, 215)), -1)

    def message(self, line):
        self.messages.append(line)
        if "▶" in line:
            self.cues.append(self.n * self.dt)

    def read(self, timeout):
        self.n += 1
        now = self.n * self.dt
        pos = round(sum(step * min(1, max(0, (now - cue - .28) / .11))
                        for step, cue in zip(self.motion, self.cues)))
        if pos not in self.images:
            view = self.wall[:, 80 + pos:80 + pos + 1280].copy()
            cv2.circle(view, (640, 360), 75, 255, 5)
            cv2.rectangle(view, (320, 0), (960, 95), 0, -1)
            self.images[pos] = view
        return 20 + now, 1000 + now, self.images[pos]


def run_series(motion, factory=Tracker, hz=30):
    s = Simulator(motion, hz)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        lines = run(s, folder, factory, s.message, lambda: 1000 + s.n * s.dt)
        assert (folder / "summary.txt").read_text().strip() == "\n".join(lines)
        with (folder / "frames.csv").open() as fp:
            trace = list(csv.DictReader(fp))
        assert len(trace) >= 594 and len(s.cues) == 6
        assert sorted(p.name for p in folder.iterdir()) == ["frames.csv", "report.html", "summary.txt"]
        report = (folder / "report.html").read_text()
        assert report.count("<svg ") == 3 and "http" not in report and "基準比" in report
        assert tuple(dict.fromkeys(int(row["trial"]) for row in trace)) == ORDER
        assert all(float(a["pts_s"]) < float(b["pts_s"]) for a, b in zip(trace, trace[1:]))
        assert all("gyro" not in row and "image" not in row for row in trace)
        assert group_summary(review(folder / "frames.csv")) == lines[7:10]
        if factory == AdaptiveTracker:
            assert any(row["method"] == "advance" for row in trace)
            assert all(row["reason"] and row["anchor_count"] for row in trace)
        print("\n".join(lines))
        return lines


def verify():
    cv2.setNumThreads(2)
    lines = run_series((14, -14, 21, -21, 28, -28))
    for n, dx in enumerate((14, -14, 21, -21, 28, -28)):
        # Subpixel interpolation and the projective fit can shift the
        # estimated center by a fraction of one source pixel.
        measured = float(lines[n+1].split()[2].removesuffix("px"))
        assert abs(measured - dx) < .15, lines
    assert "1.50倍" in lines[8] and "2.00倍" in lines[9]
    motions = (16, -16, 24, -24, 32, -32)
    lines = run_series(motions, AdaptiveTracker, 60)
    for n, dx in enumerate(motions):
        measured = float(lines[n+1].split()[2].removesuffix("px"))
        assert abs(measured - dx) < .5, lines
    assert "1.50倍" in lines[8] and "2.00倍" in lines[9]
    # Missing input does not reassign the next movement to an earlier cue.
    lines = run_series((14, -14, 0, -21, 28, -28))
    assert "保留" in lines[3] and "保留" in lines[8] and "2.00倍" in lines[9]
    f = [Frame(j/60, j/60, 0 if j < 0 else -20, 0, 1, 0, j/60) for j in range(-48, 151)]
    assert assess(1, f, 1920).move == 20
    assert not assess(2, f, 1920).valid
    assert not assess(1, [], 1920).valid
    assert not assess(1, f[:71], 1920).valid
    assert not assess(1, f[0:60]+f[76:], 1920).valid
    f[-1].dropped = 1
    assert not assess(1, f, 1920).valid
    f[-1].dropped = 0
    for r in f[20:90]:
        r.quality = 0
    assert not assess(1, f, 1920).valid
    for r in f:
        r.quality = 1
        r.y = 20 if r.t >= .2 else 0
    assert not assess(1, f, 1920).valid
    assert "保留" in group_summary([])[0]
    bad = [Reading(i, move=5 if i == 1 else 19) for i in ORDER]
    assert all("保留" in line for line in group_summary(bad))
    print("D1 synthetic prompt, timestamps, output, motion, rejection and ratio tests passed")


if __name__ == "__main__":
    verify()
