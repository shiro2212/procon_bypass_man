"""Run in this directory with python3 -m unittest discover -v."""
import unittest
from itertools import product
from evaluate import criteria, choose, legacy_rates
from physics import (np, GEAR, REFS, history, judge, polar, simulate, read_patterns, pattern,
                     shift, move, packets, delta)
from reproduce import reproduce

class Rules(unittest.TestCase):
    def test_published_boundaries(self):
        self.assertTrue(judge(np.array([1.45+0j]),polar(60)).all())
        self.assertFalse(judge(np.array([1.45+0j]),polar(59.999)).any())
        self.assertFalse(judge(np.array([1.449+0j]),polar(90)).any())

    def test_timer_endpoints(self):
        for age,g in product(range(8,13),(0,9,10,11)):
            vs=history(2.016+0j,[0j]*(5+age),2.016,1.)
            detail=judge(vs,polar(180),grace=g,window=max(10,g),return_details=True)
            self.assertEqual(detail['age'],age)
            self.assertTrue(np.all(detail['ok']==(age<=g)))

    def test_no_cross_frame_shortcut(self):
        vs=np.array([1.51+0j,polar(90,1.2)])
        d=judge(vs,1+0j)
        self.assertTrue(d[0])
        self.assertFalse(d[1] or d[2] or d[4])

    def test_same_sample_and_tie(self):
        d=judge(np.array([1.8j,1.8+0j]),1+0j,return_details=True)
        self.assertEqual(d['peak_age'],0)
        self.assertEqual(d['same_age'],1)
        self.assertEqual(list(d['ok']),[False,False,False,False,True])

    def test_zero_and_deadzone(self):
        self.assertFalse(judge(np.array([2j,.01j]),1+0j).any())
        self.assertFalse(judge(np.array([2j]),.149).any())
        self.assertFalse(judge(np.array([2j,-2j]),1)[3])
        self.assertAlmostEqual(move(1.,.1j,2.,0.),.9)
        self.assertAlmostEqual(delta(polar(179),polar(-179)),2)

    def test_cap_and_acceleration(self):
        for f in [0,.5,1]:
            vs=history(0j,polar(np.arange(300)*2.),2.016,f)
            self.assertLessEqual(abs(vs).max(),2.016+1e-10)
            self.assertLessEqual(abs(np.diff(vs)).max(),.1+1e-10)

    def test_no_refresh(self):
        p=read_patterns()['refresh']
        for refresh,age in [(True,5),(False,17)]:
            d=simulate(p,refresh=refresh)
            self.assertEqual(d['age'],age)
            self.assertEqual(d['success'],refresh)

    def test_five_patterns_distinguished(self):
        for letter,split,expected in [('a',6,'00101'),('b',6,'11001'),('c',4,'10000')]:
            p=read_patterns()['ref_'+letter]
            for k,m,g,f in product([-1,0,1],[-1,0,1],[9,10],[0,1]):
                pre,tail=shift(p,k)
                pre[split-1:split+1]=pre[split-1 if m==1 else split] if m else pre[split-1:split+1]
                vs=history(2.016+0j,pre,2.016,f)
                check=judge(np.r_[np.full(10,2.016),vs],tail[0],grace=g,window=g)
                self.assertEqual(''.join(str(int(x)) for x in check),expected)

    def test_previous_grid(self):
        rows=reproduce()
        for f,dt,old,new,*_ in rows:
            if abs(dt)<=1:self.assertEqual(old,3841)
            if dt==0:self.assertEqual(new,3841)
            if dt==-1:self.assertEqual(new,[3591,2785][f])

    def test_grace_experiment(self):
        for f in [0.,1.]:
            p=read_patterns()['grace_fast']
            d=simulate(p,start=1.6,follow=f,ref='current')
            self.assertTrue(d['success'])
            self.assertLess(d['speed'],1.45)
            self.assertFalse(simulate(p,start=1.6,follow=f,ref='same')['success'])
            self.assertFalse(simulate(p,start=1.6,follow=f,grace=0,ref='current')['success'])

    def test_gear_and_timing(self):
        for name,g in product(['common','short','short3','instant','gear'],GEAR):
            self.assertEqual(criteria(name,g,'max')[6:9],[10,30,50],(name,g))
        self.assertEqual(choose('auto',0,1.44),read_patterns()['low'])
        self.assertIsNone(choose('auto_reject',0,1.44))
        for mode in ('auto','auto_reject'):
            for speed,tag in [(1.45,'low'),(1.70,'mid'),(.94*2.016,'gp0')]:
                self.assertEqual(choose(mode,0,speed),read_patterns()[tag])

    def test_reports_are_not_frames(self):
        rows=list(legacy_rates())
        self.assertEqual(rows[0][2],58)
        self.assertEqual(rows[1][2],115)
        self.assertEqual(rows[4][2],120)
        p=pattern([90]*11,-30)
        for period in [4,8,12]:
            times=np.arange(0,500,period)
            pre,tail=packets(p,times,phase=0)
            self.assertIsNotNone(tail)
            self.assertIn(len(pre),[11,12])

    def test_shared_arrays(self):
        for name,p in read_patterns().items():
            a,r,j,h=map(p.get,['angles','radii','jump','hold'])
            self.assertTrue(len(a)==len(r)>j+h and j>=0 and h>0,name)
            self.assertTrue(all(0<=v<=1 for v in r))
            self.assertEqual((a[-1],r[-1]),(0,1))
            if name.endswith('_mirror'):
                x,y=(simulate(read_patterns()[k]) for k in (name,name[:-7]))
                np.testing.assert_allclose(x['positions'],y['positions'].conj())

    def test_wait_angles(self):
        import json
        from physics import PATTERNS
        from wait_check import rows
        from narrow import WAIT_ANGLES
        doc = json.loads(PATTERNS.read_text())
        from brake import WAIT
        self.assertEqual(doc["wait_angles"], dict(WAIT_ANGLES, brake=WAIT, hardbrake=30))
        trials = list(rows(doc))
        self.assertEqual(len(trials), 55)
        for tag, angle, wait, ok60, ok65, last60, speed, y in trials:
            p = doc['patterns'][tag]
            self.assertEqual(angle - p['angles'][p['jump']], 86 if tag == 'hardbrake' else 65)
            self.assertEqual(last60, 16, (tag, wait))
            if tag in ("short3", "line"):
                self.assertEqual(ok65, 320, (tag, wait))
                self.assertGreaterEqual(speed, 1.45)
            if wait == 0:
                self.assertEqual(y, 0)

    def test_brake_keeps_the_takeoff_and_braking_distance(self):
        data = read_patterns()
        ref, candidate = data["perpendicular"], data["brake"]
        self.assertEqual((candidate["jump"], candidate["hold"]), (13, 2))
        for key in ("angles", "radii"):
            self.assertEqual(candidate[key][:2], ref[key][:2])
            self.assertEqual(candidate[key][7:], ref[key][7:])
        a, b = simulate(ref), simulate(candidate)
        self.assertLess(abs(a["positions"][13]-b["positions"][13]), .05)
        self.assertLess(abs(a["velocities"][13]-b["velocities"][13]), .01)
        self.assertFalse(simulate(candidate, ref="peak")["success"])

    def test_brake_at_lower_start_speeds(self):
        p = read_patterns()
        for speed in (1.45, 1.60, 1.80):
            self.assertFalse(simulate(p['perpendicular'], start=speed)['success'])
            d = simulate(p['brake'],start=speed)
            self.assertTrue(d['success'])
            self.assertLess(d['speed'],1.45)
            self.assertLessEqual(d['age'],9)
        for gp, speed in product(GEAR, ('max','1.80','1.60','1.45')):
            self.assertEqual(criteria('brake',gp,speed)[10],10)

    def test_hardbrake_accelerates_then_brakes_on_a_tap(self):
        data = read_patterns()
        p = data['hardbrake']
        j = p['jump']
        self.assertEqual((j, p['hold'], p['angles'][j:]), (14, 2, [-56, -56, 0]))
        self.assertTrue(all(120 < angle < 150 for angle in p['angles'][8:j]))
        d = simulate(p, start=1., ref="same", grace=9)
        speed = abs(np.asarray(d['velocities'][:j+1]))
        np.testing.assert_array_equal(np.flatnonzero(speed >= 1.45), [7, 8])
        self.assertGreater(speed.max(), 1.52)
        self.assertTrue((np.diff(speed[8:]) < 0).all())
        self.assertLess(speed[-1], 1.11)
        self.assertTrue(d['success'])
        self.assertEqual(d['age'], 6)
        self.assertFalse(simulate(p, start=1., grace=5)['success'])
        self.assertFalse(simulate(p, start=.8)['success'])
        self.assertFalse(simulate(data['brake'], start=1.)['success'])
        full = simulate(p)
        for k in ('brake', 'perpendicular'):
            base = simulate(data[k])
            self.assertLess(full['velocities'][j].real, .9*base['velocities'][13].real)
            self.assertLess(full['speed'], base['speed'])
            self.assertLess(abs(full['pre_x']-base['pre_x']), 1.)
            self.assertLess(abs(full['pre_y']-base['pre_y']), .6)

    def test_hardbrake_release_sweep_on_shipping_pattern(self):
        import json
        from physics import PATTERNS
        from hardbrake import grid
        doc = json.loads(PATTERNS.read_text())
        p = doc['patterns']['hardbrake']
        vs = grid(p, doc['wait_angles']['hardbrake'])
        self.assertEqual(vs.shape, (25, 4896))
        for delay in range(11):
            checks = judge(vs[:p['jump']+delay+1], polar(p['angles'][p['jump']]), grace=9)
            self.assertTrue(checks.all(), delay)

    def test_line_timeline(self):
        p = read_patterns()['line']
        self.assertEqual((p['jump'], p['hold'], len(p['angles'])), (14, 2, 17))
        self.assertEqual(p['angles'][14:], [-49., -49., 0.])
        self.assertEqual(p['radii'][14:], [1., 1., 1.])

    def test_line_all_timing_and_start_cases(self):
        for gp, start in product(GEAR, ['max', '1.80', '1.60', '1.45']):
            self.assertEqual(criteria('line', gp, start)[6:9], [10, 30, 50], (gp, start))

    def test_line_and_perpendicular_do_not_have_identical_limits(self):
        p = read_patterns()
        straight = simulate(p['perpendicular'], start=1.8)
        self.assertLessEqual(straight['age'], 10)
        self.assertFalse(straight['success'])
        self.assertTrue(simulate(p['line'], start=1.8)['success'])
        # A nearly identical landing does not imply a narrower path.
        a, b = (simulate(p[k]) for k in ('line', 'perpendicular'))
        self.assertLess(abs(a['land_y']-b['land_y']), .1)
        self.assertGreater(a['lateral'], b['lateral'])

    def test_straight_and_horizon(self):
        d=simulate(pattern([0]*11,0))
        self.assertFalse(d['success'])
        self.assertAlmostEqual(d['x'],2.016*60)
        self.assertAlmostEqual(d['loss'],0)
        self.assertIsNone(d['armor'])
        for k in ['common','short','short3','instant']:
            p=read_patterns()[k]
            self.assertEqual(simulate(p,armor_delay=2)['armor'],p['jump']+3)

if __name__=="__main__": unittest.main()
