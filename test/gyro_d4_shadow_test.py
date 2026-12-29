"""Synthetic horizontal motion only. No file, device or connection needed."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Row
from shadow import METHODS, summary, trace, local_segments, local_errors, reachability


def series(xs, first=0):
    return [Row(first+k, 700+k/60, (960+x,540)) for k,x in enumerate(xs)]


def labels(rows):
    return {r.frame:list(r.center) for r in rows[::3]}


class ShadowTest(unittest.TestCase):
    def test_reachability_accounts_for_delay_gaps_and_turns(self):
        # Each of the first two positions is reachable from the origin,
        # but no single trajectory can cover both in one 12px step.
        self.assertEqual(reachability(0,[(12,17),(15,-17)]),(0,1))
        self.assertEqual(reachability(0,[(12,17),(15,-17),(18,-27)]),(0,2))
        self.assertEqual(reachability(100,[(112,17.01),(118,41)]),(1,1))
        self.assertEqual(reachability(0,[]),(0,0))
        for bad in [[(9,0)],[(13,0)],[(12,0),(12,2)],[(12,float("nan"))]]:
            with self.assertRaises(ValueError):
                reachability(0,bad)

    def test_reachability_matches_exhaustive_integer_paths(self):
        # For integer labels and step limits all interval ends are integers.
        for goals in ((-16,9,27,-5,35), (30,26,10,-12,-20), (0,20,40,10,0)):
            best = {0:0}
            for goal in goals:
                choices = {}
                for pos,score in best.items():
                    for dest in range(pos-12,pos+13):
                        updated = score+int(abs(dest-goal)<=5)
                        choices[dest] = max(choices.get(dest,0),updated)
                best = choices
            points = [(12+3*i,x) for i,x in enumerate(goals)]
            self.assertEqual(reachability(0,points)[1],max(best.values()))

    def test_weighted_velocity_uses_past_pts_and_six_frame_delay(self):
        rows = series([0,0,0,1,2,3,3]+[7]*9)
        rows[4] = replace(rows[4],pts=rows[4].pts+.002)
        state = trace(rows,"速度加重")
        # The last three baselines span 2, 3 and 4 frames, with unequal PTS.
        speed = (1/(2/60-.002)+2*2/(3/60)+3/(4/60))/4
        expected = 3+speed*.1
        self.assertAlmostEqual(state[6].change,expected)
        self.assertEqual(state[11].x,0)
        self.assertAlmostEqual(state[12].x,expected)
        self.assertEqual(state[6],trace(rows[:7],"速度加重")[6])

    def test_weighted_velocity_shares_initial_gate_and_limits(self):
        rows = series(range(0,70,2))
        for early in (False,True):
            for cap in (12.,18.):
                state = trace(rows,"速度加重",early=early,limit=cap)
                self.assertEqual(state[9].x,cap if early else 0.)
                self.assertLessEqual(abs(state[6].change),cap)
        rows[2] = replace(rows[2],center=(959,540))
        self.assertIsNone(trace(rows,"速度加重",early=True)[3].change)

    def test_stationary_relative_to_camera(self):
        rows = [replace(r,flow=(3.,0.)) for r in series(range(0,115,3))]
        lengths,errors = local_errors(rows,labels(rows))
        self.assertEqual(lengths,[len(rows)])
        for err in errors.values():
            self.assertLess(max(err),.01)

    def test_new_virtual_trial_after_flow_gap_but_never_after_target_loss(self):
        rows = [replace(r,flow=(1.,0.)) for r in series(range(60))]
        rows[16] = replace(rows[16],flow=None)
        rows[36] = replace(rows[36],stop="対象消失",center=None)
        parts = list(local_segments(rows))
        self.assertEqual([(q[0].frame,q[-1].frame) for q,_ in parts],[(0,15),(18,35)])
        self.assertEqual(parts[1][1][18],rows[18].center[0])
        lengths,errors = local_errors(rows,{r.frame:r.center for r in rows})
        self.assertEqual(lengths,[16,18])
        self.assertEqual(len(errors["等速"]),4)
        self.assertEqual(len(errors["速度加重・初動3F・上限12"]),4)

    def test_no_repeated_correction_of_pending_distance(self):
        rows = series([0]*6+[9]*22,first=500)
        s = trace(rows,"予測なし")
        self.assertEqual((s[506].x,s[506].pending,s[506].change),(0,9,9))
        self.assertEqual((s[509].x,s[509].pending,s[509].change),(0,9,0))
        self.assertEqual((s[512].x,s[512].pending,s[512].change),(9,0,0))
        self.assertEqual(s[527].x,9)

    def test_limit_and_dead_zone(self):
        rows = series([0]*6+[-29]*15+[-28]*7)
        s = trace(rows,"予測なし")
        self.assertEqual([s[k].change for k in (6,9,12,15,18,21)],[-12,-12,-5,0,0,0])
        self.assertEqual([s[k].x for k in (11,12,15,18,27)],[0,-12,-24,-29,-29])

    def test_constant_motion_and_initial_offset(self):
        rows = series(range(37),first=77)
        truth = {k:[x+8,y] for k,(x,y) in labels(rows).items()}
        result = summary(rows,truth)
        for name in ("加速考慮・初動3F・上限12","加速考慮・初動6F・上限18","加速考慮・初動3F・上限18"):
            self.assertTrue(any(name+" 5px以内9/9" in line for line in result))
        self.assertIn("予測なし 5px以内0/9",result[-3])
        for line in result[-2:]:
            self.assertIn("5px以内9/9",line)
            self.assertIn("中央値0.00",line)
        self.assertEqual(trace(rows,"予測なし")[92].x,9)
        self.assertAlmostEqual(trace(rows,"等速")[92].x,15)

    def test_turn_abstentions_stay_in_denominator_and_no_future_leak(self):
        straight = series(range(37))
        turn = series([k if k<=18 else 36-k for k in range(37)])
        for name in METHODS:
            a,b = trace(straight,name),trace(turn,name)
            self.assertTrue(all(a[k]==b[k] for k in range(19)))
        s = trace(turn,"フィルタ")
        self.assertIsNone(s[21].change)
        self.assertAlmostEqual(s[24].x,24.)
        self.assertLess(s[27].change,0.)
        self.assertIn("/9 見送り2",summary(turn,labels(turn))[-1])

    def test_stop_and_loss_leave_only_previously_committed_motion(self):
        rows = series(range(31))
        truth = labels(rows)
        for changes in (dict(center=None),dict(stop="外観または候補不明")):
            bad = rows.copy()
            bad[10] = replace(rows[10],**changes)
            s = trace(bad,"予測なし")
            self.assertTrue(all(s[k].stopped and s[k].change is None for k in range(10,31)))
            self.assertEqual((s[12].x,s[15].x,s[30].x),(6,9,9))
            self.assertIn("/7 見送り0 停止済み5",summary(bad,truth)[-3])

    def test_timestamp_jump_or_missing_frame_invalidates_remainder(self):
        rows = series(range(28))
        truth = labels(rows)
        for changes in (dict(pts=rows[12].pts+.04),dict(pts=float("nan")),
                        dict(stop="同一画像")):
            bad = rows.copy()
            bad[12] = replace(rows[12],**changes)
            for name in METHODS:
                s = trace(bad,name)
                self.assertTrue(s[11].valid)
                self.assertFalse(s[12].valid or s[27].valid)
                self.assertEqual((s[12].x,s[12].pending),(0,0))
            self.assertIn("時刻不良6",summary(bad,truth)[-1])
        missing = rows[:12]+rows[13:]
        self.assertIn("5px以内0/6",summary(missing,truth)[-2])

    def test_stationary_and_absent_labels(self):
        rows = series([0]*25)
        truth = labels(rows)
        truth[15] = None
        for name in METHODS:
            self.assertEqual(trace(rows,name)[24].x,0.)
        self.assertIn("目視4/5点",summary(rows,truth)[2])
        self.assertIn("5px以内4/4",summary(rows,truth)[-1])
        self.assertIn("採点不可",summary(rows,{})[0])
        self.assertIn("採点不可",summary([],{})[0])


if __name__=="__main__":
    unittest.main()
