"""Time, identity and fallback checks for ordinary 100 ms replay forecasts."""
from dataclasses import replace
from math import dist
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_pan import PanForecast, _Step, _correct, _lead, _observe
from enemy_track import Observation


def item(identity=1,x=620.,y=410.):
    return Observation(identity,(x-14,y-28,x+14,y+28),.6,(x,y),True,
                       (x+12,y),False,((x,y),))


def step(x,background=None,*,optical=True,measured=True):
    return _Step((float(x),0.),optical,
                 None if background is None else (float(background),0.),measured)


class PanForecastTest(unittest.TestCase):
    def test_uses_actual_pts_for_texture_and_scenery(self):
        current = item(x=626.)
        with patch("enemy_pan._backtrack",return_value=(.87,current.box)), \
             patch("enemy_pan._background",return_value=((3.,0.),.8)):
            a = _observe(None,None,item(),current,.020)
            b = _observe(None,None,item(),current,.010)
        self.assertEqual(a,step(5.,2.5))
        self.assertEqual(b,step(10.,5.))

    def test_unreliable_flow_does_not_drive_lead(self):
        for match in (None,(.64,item().box),(.9,item(x=655.).box)):
            with patch("enemy_pan._backtrack",return_value=match), \
                 patch("enemy_pan._background") as fit:
                s = _observe(None,None,item(),item(),1/60)
                self.assertFalse(s.optical)
                self.assertIsNone(s.background)
                fit.assert_not_called()
        with patch("enemy_pan._backtrack",side_effect=cv.error()):
            self.assertFalse(_observe(None,None,item(),item(),1/60).optical)

    def test_bad_camera_uses_flow_and_not_zero_pan(self):
        for outcome in (dict(return_value=None),dict(return_value=((float("nan"),0.),.97)),
                        dict(side_effect=cv.error())):
            with patch("enemy_pan._backtrack",return_value=(.9,item().box)), \
                 patch("enemy_pan._background",**outcome):
                s = _observe(None,None,item(),item(),1/60)
                self.assertTrue(s.optical)
                self.assertIsNone(s.background)
                self.assertEqual(_lead([s]*4)[0],"flow")

    def test_static_constant_reversing_and_accelerating_camera(self):
        for camera,expected in [([0]*4,"steady"),([4]*4,"steady"),
                                ([-2,2,-2,2],"shake"),([2,4,6,8],"trend")]:
            steps = [step(x+1,x) for x in camera]
            mode,lead,ratio = _lead(steps)
            self.assertEqual(mode,expected)
            self.assertEqual(ratio,0. if expected=="shake" else 1.)
            if expected=="shake":
                self.assertLess(abs(lead[0]),3*4.5)
            self.assertEqual(lead[1],0.)

    def test_camera_conflict_or_missing_recent_pair_uses_texture(self):
        for prior in (step(0,10),step(0),step(0,optical=False)):
            self.assertEqual(_lead([step(3,3)]*2+[prior,step(2,2)])[0],"flow")

    def test_fast_sweep_requires_four_consistent_measured_intervals(self):
        steady = step(35,optical=False)
        self.assertEqual(_lead([steady]*4)[0],"sweep")
        for other in (step(17),step(-35),step(34,measured=False)):
            mode,p,_ = _correct(item(),[steady,other,steady,steady])
            self.assertEqual((mode,p),("weak",item().prediction))
        self.assertEqual(_lead([steady]*3+[step(22,optical=False)])[0],"weak")

    def test_short_history_bounds_and_correction_limit(self):
        steps = [step(20,20)]*4
        r = item()
        self.assertEqual(_correct(r,steps[1:])[:2],("short",r.prediction))
        mode,p,_ = _correct(r,steps)
        self.assertEqual(mode,"steady")
        self.assertAlmostEqual(dist(r.prediction,p),36.)
        edge = item(x=1900.)
        self.assertEqual(_correct(edge,steps)[:2],("bounds",edge.prediction))

    def test_restart_clears_steps_and_checks(self):
        for index,t,dup,prev in [(4,.2,False,1),(5,4/60,False,1),(4,4/60,True,1),
                                (4,4/60,False,None),(4,.051,False,1)]:
            state = PanForecast()
            with patch("enemy_pan._observe",return_value=step(5,5)):
                for i in range(4):
                    state.update(i,i/60,1,1,[item()])
                old = state.active[1]
                result,log = state.update(index,t,prev,1,[item()],duplicate=dup)
            self.assertEqual(result,[item()])
            if dup:
                self.assertFalse(state.active)
                self.assertFalse(log)
            else:
                self.assertIsNot(old,state.active[1])
                self.assertEqual(log[0][1],"short")

    def test_missing_id_cannot_inherit_another_history(self):
        p = PanForecast()
        grid = replace(item(-3000000000),grid_checked=True,grid_followed=True)
        with patch("enemy_pan._observe",return_value=step(5,5)):
            for i in range(4):
                p.update(i,i/60,1,1,[item(),item(2),grid])
            p.update(4,4/60,1,1,[item(2),grid])
            rows,events = p.update(5,5/60,1,1,[item(),item(2),grid])
        self.assertEqual([z[1] for z in events],["short","steady"])
        self.assertEqual(rows[0],item())
        self.assertNotEqual(rows[1].prediction,item(2).prediction)
        self.assertIs(rows[2],grid)
        self.assertEqual(set(p.active),{1,2})

    def test_no_forecast_created_and_caution_preserved(self):
        p = PanForecast()
        muted = replace(item(),prediction=None)
        warned = replace(item(2),caution=True)
        with patch("enemy_pan._observe",return_value=step(5,5)):
            for i in range(6):
                rows,log = p.update(i,i/60,1,1,[muted,warned])
        self.assertEqual(len(log),1)
        self.assertIs(rows[0],muted)
        self.assertTrue(rows[1].caution)
        self.assertEqual(p.summary()["forecasts"],6)

    def test_corrected_miss_can_warn_later_without_changing_v22(self):
        p = PanForecast()
        original = item()
        with patch("enemy_pan._observe",return_value=step(6,6)):
            for i in range(11):
                rows,log = p.update(i,i/60,1,1,[original])
                self.assertEqual(rows[0].caution,i==10)
        self.assertEqual(original,item())


if __name__=="__main__":
    unittest.main()
