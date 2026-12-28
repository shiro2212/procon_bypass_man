"""Synthetic D1 replay on monotonic clocks. No devices or network required."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from clock_bounds import estimate, preflight


MS = 1_000_000
S = 1000 * MS
PI = 578_903 * S
MAC = 91_337 * S


def batch(start=0, drift=lambda dt: 0, out=MS, back=2*MS):
    result = []
    for i in range(8):
        r = start + i*40*MS
        u = r + 100_000
        result.append((MAC + r + drift(r) - out, PI + r, PI + u,
                       MAC + u + drift(u) + back))
    return result


class ClockTest(unittest.TestCase):
    def test_replay_contains_true_time(self):
        for drift in (lambda t: 0, lambda t: t//5000, lambda t: -t//5000,
                      lambda t: (21*S-abs(t-21*S))//5000):
            before = batch(drift=drift, out=40_000, back=7*MS)
            after = batch(42*S, drift, out=7*MS, back=40_000)
            for dt in (S, 21*S+999, 40*S+123):
                event = (PI+dt)//1000
                bounds = estimate(before, after, event)
                true_time = (MAC+dt+drift(dt))/S
                self.assertLessEqual(bounds[0],true_time)
                self.assertGreaterEqual(bounds[1],true_time)
                self.assertLessEqual(bounds[1]-bounds[0],.020)
                replay = json.loads(json.dumps([before, after, event]))
                self.assertEqual(estimate(*replay),bounds)

    def test_use_all_probes_and_preserve_asymmetry(self):
        # The best RTT alone leaves almost 4 ms of uncertainty. The two
        # directions of queueing constrain opposite sides of the interval.
        probes = batch(out=1_000,back=4*MS)
        probes[2] = batch(out=4*MS,back=1_000)[2]
        self.assertAlmostEqual(preflight(probes[:5]),4.101)
        low,high = estimate(probes,batch(40*S),(PI+S)//1000)
        self.assertLess(high-low,.0005)
        self.assertTrue(low <= (MAC+S)/S <= high)

    def test_malformed_and_missing(self):
        good = batch()
        for wrong in (None,[],good[:4],good[::-1],good+good,good[:5]+[None],
                      good[:5]+[[1,2]], good[:5]+[[0,1,2,3,4]]):
            with self.assertRaises(ValueError):
                preflight(wrong)
        for value in (None,False,-1,1.0,"30",float("nan"),2**63):
            with self.assertRaises(ValueError):
                preflight([(value,*good[0][1:])]+good[1:])
            with self.assertRaises(ValueError):
                estimate(good,batch(42*S),value)
        a,r,u,b = good[0]
        for row in ((a,r,u,a), (a,u,r,b), (a,r,r+20*MS,b)):
            with self.assertRaises(ValueError):
                preflight([row]+good[1:])

    def test_no_extrapolation_or_stale_session(self):
        after = batch(40*S)
        for dt in (0,280*MS+100_000,40*S,50*S):
            with self.assertRaises(ValueError):
                estimate(batch(),after,(PI+dt)//1000)
        with self.assertRaises(ValueError):
            estimate(batch(),batch(91*S),(PI+S)//1000)
        with self.assertRaises(ValueError):
            estimate(batch(),batch(200*MS),(PI+S)//1000)

    def test_discontinuity_rtt_and_uncertainty(self):
        for delta in (30*MS,-30*MS):
            bad = batch(40*S,lambda _: delta)
            self.assertAlmostEqual(preflight(bad),3.1)
            with self.assertRaises(ValueError):
                estimate(batch(),bad,(PI+S)//1000)
            with self.assertRaises(ValueError):
                preflight(batch()[:4]+batch(drift=lambda _: delta)[4:])
        with self.assertRaises(ValueError):
            preflight(batch(out=8*MS,back=2*MS))
        # Each batch passes independently but the middle event has
        # drift and network bounds that together exceed the 10 ms limit.
        slow = batch(out=4*MS,back=5*MS)
        self.assertAlmostEqual(preflight(slow),9.1)
        with self.assertRaisesRegex(ValueError,"±10ms"):
            estimate(slow,batch(76*S,out=4*MS,back=5*MS),(PI+38*S)//1000)


if __name__ == "__main__":
    unittest.main()
