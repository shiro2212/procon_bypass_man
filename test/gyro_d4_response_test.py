"""Bounded short-window forecasts and offline delayed cursor comparisons."""
from dataclasses import replace
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Row
from forecast import damped, turning
from replay_score import identity_check
from shadow import trace


def sample(xs):
    return [Row(i,i/60,(700+x,240)) for i,x in enumerate(xs)]


class ResponseTest(unittest.TestCase):
    def test_no_lead_at_rest_and_slow_motion_retains_base(self):
        for v in (0,1,-1):
            path = [(r.pts,*r.center) for r in sample([v*i for i in range(7)])]
            self.assertEqual(turning(path,.1),damped(path,.1))
            self.assertEqual(turning(path,0),path[-1][1:])

    def test_speeding_up_braking_and_axis_independence(self):
        for direction in (-1,1):
            for xs,sign in (([0,3,8,15,24],1),([0,9,16,21,24],-1)):
                path = [(r.pts,*r.center) for r in sample([k*direction for k in xs])]
                x,y = turning(path,.1)
                self.assertEqual(240,y)
                self.assertGreater(sign*direction*(x-damped(path,.1)[0]),0)

    def test_refuse_timestamp_gaps_and_forecasts_outside_view(self):
        path = [(i/60,1850+i*14,200) for i in range(5)]
        for bad in [path,path[1:],path[:3]+[path[2]]+path[4:]]:
            self.assertIsNone(turning(bad,.1))
            self.assertIsNone(turning(bad,.1,paired_x=True))
        for h in (-.1,.21,float('nan')):
            self.assertIsNone(turning(path,h))
            self.assertIsNone(turning(path,h,paired_x=True))

    def test_early_response_shares_budget_and_accounts_for_motion_in_flight(self):
        rows = sample(range(40))
        for limit in (12,18):
            states = trace(rows,"直近5枚",early=True,limit=limit)
            self.assertAlmostEqual(states[3].change,9.)
            self.assertAlmostEqual(states[6].change,3.)
            self.assertAlmostEqual(states[9].x,9.)
            self.assertAlmostEqual(states[12].x,12.)
            self.assertTrue(all(abs(r.change or 0)<=limit for r in states.values()))
        self.assertIsNone(trace(rows,"直近5枚")[3].change)
        with self.assertRaises(ValueError):
            trace(rows,"直近5枚",early=True,limit=300)

    def test_early_response_requires_consistency_and_valid_timestamps(self):
        for xs in ([0,1,-1,3],[0,0,0,5],[1,2,3,16],[0,.1,.2,.3]):
            self.assertIsNone(trace(sample(xs),"直近5枚",early=True)[3].change)
        rows = sample(range(26))
        for r in (replace(rows[3],stop="lost"),replace(rows[3],pts=.055)):
            self.assertIsNone(trace(rows[:3]+[r],"直近5枚",early=True)[3].change)

    def test_future_change_and_stop_cannot_change_an_earlier_command(self):
        a = sample([k*2 for k in range(26)])
        b = a.copy()
        b[8] = replace(b[8],center=None,stop="lost")
        for mode in ("加速考慮","直近5枚"):
            st = trace(b,mode,early=True)
            ref = trace(a,mode,early=True)
            self.assertEqual([st[i] for i in range(8)],[ref[i] for i in range(8)])
            self.assertTrue(all(st[i].change is None for i in range(8,len(st))))

    def test_only_explicit_null_labels_count_as_unknown(self):
        rows = sample([0]*10)
        goal = {0:(700,240),3:(700,240),6:None,9:None}
        other = {k:(800,240) for k in goal}
        line = identity_check(rows,goal,other)
        self.assertIn("追跡1/1点",line)
        self.assertIn("対象中心不明時の出力2/2点",line)

    def test_identity_diagnostic_distinguishes_absence_ambiguity_and_alarm(self):
        rows = sample([0,15,0,0,0,0])
        rows[5] = replace(rows[5],center=None,stop="lost")
        goal = {i:(700,240) for i in range(6)}
        alt = {i:(720,240) for i in range(6)}
        alt[2] = (709,240)
        goal[3] = None
        line = identity_check(rows,goal,alt)
        self.assertIn("追跡2/3点",line)
        self.assertIn("別個体に近い1点",line)
        self.assertIn("比較外1点",line)
        self.assertIn("対象中心不明時の出力1/1点",line)
        with self.assertRaises(ValueError):
            identity_check(rows,goal,goal)


if __name__=="__main__":
    unittest.main()
