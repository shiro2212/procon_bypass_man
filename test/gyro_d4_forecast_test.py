"""Causal screen-space extrapolation. Synthetic tracks, no device access."""
from collections import deque
from math import hypot
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from forecast import estimate, linear


def track(xs,ys=None):
    if ys is None:
        ys = [0]*len(xs)
    return [(n/60, 960+x, 540+y) for n,(x,y) in enumerate(zip(xs,ys))]


class ForecastTest(unittest.TestCase):
    def test_constant_velocity_irregular_clock(self):
        ts = (0,.015,.032,.051,.068,.081,.1,.114,.133)
        for fn in (linear,estimate):
            for horizon in (0.,.05,.1,.2):
                for n in (5,9):
                    for vx,vy in ((120,-65),(-8,3),(0,-191),(0,0)):
                        s = [(8000+t,810+vx*t,300+vy*t) for t in ts[:n]]
                        x,y = fn(s,horizon)
                        self.assertAlmostEqual(x,810+vx*(ts[n-1]+horizon))
                        self.assertAlmostEqual(y,300+vy*(ts[n-1]+horizon))

    def test_sample_errors_never_become_zero_filled_positions(self):
        s = track(range(9))
        for fn in (linear,estimate):
            for samples in (None,[],s[:4],s[:4]+s[5:],s[:5]+s[4:],
                            list(reversed(s)),s[:5]+[(5/60,345)],
                            [(0.,None,97)]+s[1:],s[:5]+[None]+s[6:],
                            s[:8]+[(8/60,True,1)],s[:8]+[(8/60,1,float("inf"))],
                            s[:8]+[(8/60,1,1080)],s[:8]+[(8/60,1920,1)],
                            s[:8]+[(7/60+.005,1,1)]):
                self.assertIsNone(fn(samples,.1))
            for h in (-.1,.201,True,None,float("nan"),"0.1"):
                self.assertIsNone(fn(s,h))

    def test_forecast_outside_screen_is_rejected(self):
        for fn in (linear,estimate):
            self.assertIsNone(fn(track([950+n for n in range(9)]),.1))
            self.assertIsNone(fn(track([0]*9,[-530-n for n in range(9)]),.1))

    def test_declines_jumps_turns_and_stops(self):
        for xs in ([0,1,2,3,4,5,6,7,6], [0,1,2,3,4,3,2,1,0],
                   [8,7,6,5,4,3,2,2,2], [1,1,1,1,5,1,1,1,1],
                   [40*n for n in range(9)], [0,6,12,18,24,24,24]):
            path = track(xs)
            self.assertIsNone(estimate(path,.1),xs)
            self.assertIsNotNone(linear(path,.1))
        self.assertIsNone(estimate(track([0,2,4,6,8,8,8,8,8],[0,0,0,0,0,2,4,6,8]),.1))

    def test_only_latest_window_and_no_mutation(self):
        older = track([50,60,70,90])
        recent = track([2*i for i in range(9)])
        for fn in (linear,estimate):
            q = deque(older+recent)
            self.assertEqual(fn(q,.1),fn(recent,.1))
            self.assertEqual(list(q),older+recent)

    def test_resists_small_localization_error(self):
        xs = [2*i for i in range(9)]
        xs[7] += 1.5
        data = track(xs)
        fit = estimate(data,.1)
        self.assertEqual(fit,(988.,540.))
        self.assertGreater(linear(data,.1)[0],fit[0])
        x,y = estimate(track([-.25,.2,-.1,.18,.3,-.1,-.15,.1,.08]),.2)
        self.assertLess(hypot(x-960,y-540),.35)


if __name__=="__main__":
    unittest.main()
