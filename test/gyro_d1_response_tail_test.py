"""Synthetic PTS traces only. No input devices or recordings."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from response_tail import split_response, response_lines


def record(sign=1, fps=60, extra=4.):
    t = np.arange(-fps//2, fps*2.5) / fps
    x = np.interp(t, [0., .3, .5, 1.4], [0., 0., 8., 8.+extra])
    return dict(reason="", command=sign*14, move=(8.+extra)*sign, trace=list(zip(t, sign*x)))


class SplitTest(unittest.TestCase):
    def test_signed_motion(self):
        for sign in (1,-1):
            for fps in (30, 60, 120):
                for extra in (-1., 0., 3.):
                    r = record(sign, fps, extra)
                    result = split_response(r, .75)
                    self.assertGreater(result.crossing, .3+.75/40)
                    self.assertLessEqual(result.crossing, .3+.75/40+1/fps)
                    self.assertAlmostEqual(result.early, np.interp(result.crossing+.18,
                                           [.3,.5,1.4],[0.,8.,8.+extra]))
                    self.assertAlmostEqual(result.early + result.extra, 8+extra)

    def test_missing_false_or_early_start(self):
        for mode in ("gap", "invalid", "opposite", "spike", "no_start", "pre", "out_of_order", "late"):
            row = record()
            trace = row["trace"]
            n = next(i for i,(t,_) in enumerate(trace) if t >= .2)
            if mode == "gap":
                del trace[n+13]
            if mode == "invalid":
                trace[n] = (trace[n][0],None)
            if mode in ("opposite","spike"):
                trace[n] = (trace[n][0], -1. if mode == "opposite" else 1.)
            if mode == "no_start":
                trace[:] = [(t,0.) for t,x in trace]
            if mode == "pre":
                trace[n-13] = (trace[n-13][0], 1.)
            if mode == "out_of_order":
                trace[n] = trace[n-1]
            if mode == "late":
                trace[:] = [(t+1.6, x) for t,x in trace]
            self.assertIsNone(split_response(row,.75), mode)

    def test_exclusions(self):
        for item in (dict(command=0),dict(move=.7),dict(move=-10.),dict(reason="中断"),dict(move=None)):
            self.assertIsNone(split_response(dict(record(),**item), .75))
        self.assertIsNone(split_response(record(), None))
        self.assertFalse(response_lines([record()],None,[14]))
        self.assertFalse(response_lines([record()],.75,[18]))
        lines = response_lines([record(),record(-1),dict(record(),move=.01),
                                dict(record(),reason="中断")], .75, [14])
        self.assertIn("2/3", lines[-1])


if __name__ == "__main__":
    unittest.main()
