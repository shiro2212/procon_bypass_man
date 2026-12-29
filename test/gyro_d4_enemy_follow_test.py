"""Safety gates and PTS-based forecasts for v21 tile tracks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gyro_d4_enemy_grid_replay_test import frames
from enemy_follow import GridFollow, _forecast
from enemy_track import Detection, Observation


def hit(identity,x,grid=True):
    item = Detection((x,330,x+44,390),.45)
    return Observation(identity,item.box,item.score,item.center,True,None,False,
                       (item.center,),grid_checked=grid)


class GridFollowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = [im for i,t,im in frames(9)]

    def setUp(self):
        self.follow = GridFollow()

    def step(self,i,*hits,rejected=(),duplicate=False,stamp=None):
        return self.follow.update(i,i/60 if stamp is None else stamp,
                                  self.images[i-1] if i else None,self.images[i],
                                  list(hits),rejected,duplicate=duplicate)

    def test_motion_uses_pts_and_only_two_latest_intervals(self):
        path = [(0,99,400),(.016,105,400),(.032,108,400),(.049,110,399),(.068,112,398)]
        self.assertIsNone(_forecast(path[1:]))
        x,y = _forecast(path)
        self.assertAlmostEqual(x,112+4*.1/.036)
        self.assertAlmostEqual(y,398-2*.1/.036)
        for last in ((.032,112,398),(.090,112,398),(.068,200,400)):
            self.assertIsNone(_forecast(path[:-1]+[last]))
        for x,y in ((-1,330),(1920,330),(300,119),(300,830)):
            self.assertIsNone(_forecast([(i/60,x,y) for i in range(5)]))

    def test_one_hit_allows_only_two_image_steps_without_forecasts(self):
        self.step(0,hit(-1,1120))
        for i in (1,2):
            (row,),audit = self.step(i)
            self.assertEqual((row.id,row.gap,row.score,row.prediction),(-1,i,None,None))
            self.assertEqual(audit[0][1:3],(None,"flow"))
        self.assertEqual(self.step(3),([],[]))
        self.assertEqual(self.step(4),([],[]))

    def test_multiple_hits_expire_after_three_frames_or_55_ms(self):
        for dt,limit in ((1/60,3),(.020,2)):
            self.follow = GridFollow()
            self.step(0,hit(-1,1120))
            self.step(1,hit(-2,1123),stamp=dt)
            for i in range(2,limit+2):
                (row,),_ = self.step(i,stamp=dt*i)
                self.assertEqual((row.id,row.gap,row.prediction),(-1,i-1,None))
            self.assertEqual(self.step(limit+2,stamp=dt*(limit+2)),([],[]))

    def test_pixel_motion_ignores_box_jitter_on_rejoin(self):
        for i in range(3):
            self.step(i)
        self.step(3,hit(-1,1129))
        self.step(4)
        (r,),audit = self.step(5,hit(-2,1143))  # measured center jumps 8 px
        self.assertEqual((r.id,r.gap,r.center),(-1,0,(1165.,360.)))
        self.assertEqual(audit[0][:3],(-1,-2,"link"))
        self.assertAlmostEqual(r.prediction[0],r.center[0]+18,delta=1.)
        self.assertEqual(self.follow.summary()["rejoined"],1)

    def test_discontinuities_and_duplicate_clear_history(self):
        for i,kw in ((2,{}),(1,dict(stamp=.033)),(1,dict(stamp=.008)),(1,dict(duplicate=True))):
            self.follow = GridFollow()
            self.step(0,hit(-1,1120))
            self.assertEqual(self.step(i,**kw),([],[]))
            self.assertEqual(self.step(i+1),([],[]))

    def test_ambiguous_targets_and_converging_tracks_start_fresh(self):
        self.step(0,hit(-1,1120))
        rows,audit = self.step(1,hit(-2,1121),hit(-3,1125))
        self.assertEqual([r.id for r in rows],[-2,-3])
        self.assertTrue(all(a[2]=="start" for a in audit))
        (r,),audit = self.step(2,hit(-4,1126))
        self.assertEqual(r.id,-4)
        self.assertEqual(audit[0][2],"start")
        self.assertEqual(self.follow.summary()["links"],0)

    def test_existing_and_vetoed_rows_block_fill(self):
        rival = hit(10,1123,grid=False)
        for rows,rejected in (([rival],[]),([],[rival])):
            self.follow = GridFollow()
            self.step(0,hit(-1,1120))
            self.assertEqual(self.step(1,*rows,rejected=rejected),(rows,[]))
            self.assertEqual(self.step(2),([],[]))

    def test_team_loss_teammates_devices_and_bad_colors_stop_fill(self):
        for name,value in (("_teams",None),("teammate",True),("signature","device"),
                           ("_colors",(0.,0.,0.,0.,0.,.5))):
            self.follow = GridFollow()
            self.step(0,hit(-1,1120))
            with patch("enemy_follow."+name,return_value=value):
                self.assertEqual(self.step(1),([],[]))
            self.assertEqual(self.step(2),([],[]))


if __name__=="__main__":
    unittest.main()
