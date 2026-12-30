"""Synthetic pan proof, safety stops and paired replay invariants."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live
from balloon_pursuit import _PanMotion,create_trial
from balloon_pursuit_compare import fixed_check
from preview_track import View
from gyro_d5_balloon_speed_test import example,CASE


def sequence(n=14,*,relative=4.,steady=3):
    x,y = 1020.,240.
    for i in range(n):
        frame = live.Frame(i,i/60,None,i/60+.005)
        flow = None
        if i:
            flow = (1.,0.) if i<=steady else (7.,5.)
            x += flow[0]+relative
            y += flow[1]
        yield View(frame,"TRACKING",(x,y),90.,prediction=(x+15,y),flow=flow)


class Pan(unittest.TestCase):
    def test_each_direction_and_original_path(self):
        for dx in (-4.,4.):
            m = _PanMotion([])
            self.assertEqual([m.update(v) for v in sequence(relative=dx)],[False]*10+[True]*4)
            self.assertEqual(m.events,[dict(frame=10,kind="measured_pan")])
        m = _PanMotion([])
        self.assertEqual([m.update(v) for v in sequence(steady=14)],[False]*5+[True]*9)
        self.assertFalse(m.events)

    def test_camera_only_or_no_steady_evidence(self):
        for params in (dict(relative=0),dict(relative=.5),dict(steady=0),dict(steady=2)):
            m = _PanMotion([])
            self.assertFalse(any(m.update(v) for v in sequence(**params)))
            self.assertFalse(m.events)

    def test_drop_gap_reversal_discontinuous_scale_and_large_vertical_shift(self):
        from dataclasses import replace
        for fields in (dict(flow=None),dict(flow=(16.,5.)),dict(flow=(7.,13.)),
                       dict(height=110.),dict(flow=(7.,-2.)),dict(flow=(2.,5.))):
            m = _PanMotion([])
            views = list(sequence())
            views[6] = replace(views[6],**fields)
            self.assertFalse(any(m.update(v) for v in views))
        m = _PanMotion([])
        self.assertFalse(any(m.update(v) for v in sequence() if v.frame.index!=5))

    def test_simulated_pan_only_issues_after_two_zeros(self):
        views = list(sequence())
        self.run_trial(views)
        self.assertEqual(self.trial.link.decisions,[0,0,-60,-60])
        self.assertIs(type(self.trial.link),live.Simulation)

    def run_trial(self,views,*,late=False,healthy=True):
        self.trial = create_trial(Mock(),None,Mock(),clock=lambda:self.now)
        self.addCleanup(self.trial.reset)
        self.trial.clicked_at = .005
        self.trial.preview.rows = (i for i in ())
        with patch.object(self.trial.preview,"feed",side_effect=views):
            for v in views:
                self.now = v.frame.received+(.036 if late and v.frame.index==12 else .004)
                view = self.trial.step(v.frame,healthy=lambda:healthy)
                if view.status=="STOP":
                    break
        return view

    def test_no_late_unhealthy_or_unverified_pan_grant(self):
        from dataclasses import replace
        self.assertEqual(self.run_trial(list(sequence()),late=True).reason,"STALE")
        self.assertEqual(self.trial.link.decisions,[0,0])
        self.assertEqual(self.run_trial(list(sequence()),healthy=False).reason,"STALE")
        self.assertFalse(self.trial.link.decisions)
        views = list(sequence())
        views[12] = replace(views[12],flow=(7.,8.))
        views[13] = replace(views[13],flow=(7.,9.),center=(views[13].center[0],views[13].center[1]+4))
        view = self.run_trial(views)
        self.assertEqual(view.status,"VERIFY")
        self.assertEqual(self.trial.link.decisions[-1],0)

    def test_sparse_path_never_seeds_or_bridges_a_lost_click(self):
        image = np.zeros((1080,1920,3),np.uint8)
        trial = create_trial(Mock(),None,Mock(),clock=lambda:.010)
        self.addCleanup(trial.reset)
        with patch("balloon_pursuit.verify_slim",return_value=False),patch("balloon_pursuit._slim") as extra:
            self.assertFalse(trial._verify(image,(920,360),81))
            trial.current = live.Frame(2,.033,image,.038)
            trial.previous = next(sequence())
            trial.origin = np.zeros((80,64),np.uint8)
            self.assertFalse(trial._verify(image,(920,360),81))
            extra.assert_not_called()
            trial.reset()
            self.assertIsNone(trial.origin)
            self.assertIsNone(trial.previous)
            self.assertIsNone(trial.current)

    def test_sparse_verification_needs_bidirectional_match_and_current_frame(self):
        image = np.zeros((1080,1920,3),np.uint8)
        trial = create_trial(Mock(),None,Mock(),clock=lambda:self.now)
        self.addCleanup(trial.reset)
        self.now = .027
        trial.previous = View(live.Frame(0,0,image,.005),"TRACKING",(920,360),81.)
        trial.current = live.Frame(1,.016,image,.021)
        trial.origin = np.zeros((80,64),np.uint8)
        with patch("balloon_pursuit.verify_slim",return_value=False), \
                patch("balloon_pursuit._slim",return_value=True), \
                patch("balloon_pursuit._consistent",return_value=False) as match:
            self.assertFalse(trial._verify(image,(920,360),81))
            match.assert_called_once()
            match.return_value = True
            self.assertFalse(trial._verify(image.copy(),(920,360),81))
            self.assertFalse(trial._verify(image,(940,360),81))
            self.assertFalse(trial._verify(image,(920,360),95))
            def late(*unused):
                self.now += .030
                return True
            match.side_effect = late
            self.assertFalse(trial._verify(image,(920,360),81))
            self.assertFalse(trial.events)
            self.now = .027
            match.side_effect = None
            self.assertTrue(trial._verify(image,(920,360),81))
            self.assertEqual(trial.events,[dict(frame=1,kind="sparse_body")])

    def test_fixed_check_protects_existing_measurements(self):
        old = example()
        for t in old["trace"]:
            t["prediction"] = [t["xy"][0]+12,520]
        z = dict(CASE,reference=[])
        fixed_check(old,deepcopy(old),z)
        for field in ("flow","height","xy","prediction","velocity","decision","caution"):
            changed = deepcopy(old)
            changed["trace"][-1][field] = "corrupt"
            with self.subTest(field=field),self.assertRaises(ValueError):
                fixed_check(old,changed,z)
        x = deepcopy(old)
        x["trace"].pop()
        with self.assertRaisesRegex(ValueError,"Shortened"):
            fixed_check(old,x,z)


if __name__=="__main__":
    unittest.main()
