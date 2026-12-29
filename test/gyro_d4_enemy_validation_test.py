"""Validation split, visual references, sparse labels and paired clocks."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
import enemy_validation as ev


def observation(i=30,identity=1,prediction=True):
    return dict(frame=str(i),pts=str(i/60),id=str(identity),x1="100",x2="136",
                y1="300",y2="364",x="118",y="332",confirmed="1",gap="0",
                target_pts=str(i/60+.1) if prediction else "",
                pred_x="139" if prediction else "",pred_y="332" if prediction else "",
                caution="0")


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.windows = {str(k):dict(recording="x",first=1000*k,start=1000*k+25,
                                    end=1000*k+925,stop=1000*k+933) for k in range(4)}
        self.entry = dict(role="validation",recording="x",train=0,val=0)

    def test_reject_exposed_reserved_or_repeated_sources(self):
        ev.validate_split([self.entry],self.windows)
        for unsafe in (dict(train=1),dict(val=1),dict(role="reserved"),dict(role="development")):
            with self.assertRaises(ValueError):
                ev.validate_split([dict(self.entry,**unsafe)],self.windows)
        with self.assertRaises(ValueError):
            ev.validate_split([self.entry,self.entry],self.windows)

    def test_validate_every_window_and_trailing_images(self):
        with self.assertRaises(ValueError):
            ev.validate_split([self.entry,dict(self.entry,recording="missing")],self.windows)
        with self.assertRaises(ValueError):
            ev.validate_split([self.entry],dict(list(self.windows.items())[:3]))
        for edit in (self.windows["1"],dict(stop=932),dict(start=24),dict(end=926)):
            with self.assertRaises(ValueError):
                ev.validate_split([self.entry],{**self.windows,"0":dict(self.windows["0"],**edit)})

    def test_elapsed_time_not_fixed_number_of_images(self):
        stamps = {i:i/60 for i in range(10)}
        stamps.pop(6)
        self.assertIsNone(ev.target(stamps,0))
        stamps[5] = .102
        self.assertEqual(ev.target(stamps,0),5)

    def test_first_id_sampling_ignores_future_success(self):
        times = {i:i/60 for i in range(100)}
        rows = [observation(i=30+i,identity=i+1) for i in range(8)]
        rows += [observation(i=55),observation(i=50,identity=-3)]
        markers = ev.markers(rows,times,25,60)
        self.assertEqual(len(markers),6)
        self.assertEqual((markers[0]["frame"],markers[0]["id"]),(30,1))
        self.assertEqual(markers[-1]["id"],-3)
        self.assertEqual(markers,ev.markers([dict(r,pred_x="450") for r in rows[::-1]],times,25,60))

    def test_one_to_one_maximizes_hits_first(self):
        truth = [(6,0,36,30),(0,0,30,30)]
        boxes = [(5,0,35,30),(14,0,44,30)]
        self.assertEqual([(i,j) for i,j,s in ev.match(truth,boxes)],[(0,1),(1,0)])

    def test_unclear_is_not_ground_truth_and_75_is_not_small(self):
        r = observation()
        labels = [dict(r,status="enemy",y2="375"),dict(r,status="unclear",x1="400",x2="436")]
        tracks = {"v23":{30:[r,dict(r,x1="400",x2="436")]}}
        result, = ev.score_boxes("x",labels,tracks)
        self.assertEqual((result["hits"],result["under75"],result["enemies"]),(1,0,1))
        self.assertEqual((result["unmatched"],result["near_unclear"]),(1,1))

    def test_scores_stay_separate_and_coverage_is_fixed(self):
        times = {i:i/60 for i in range(933)}
        labels = [dict(frame=i,status="empty") for i in range(55,925,120)]
        tracks = {v:[observation(),observation(36,prediction=False)] for v in ev.VERSIONS}
        tracks["v23"][0]["pred_x"]="138"
        ref = dict(frame=30,id=1,target=36,status="enemy",x=139,y=332)
        def run(refs):
            return ev.evaluate_window("0",self.windows["0"],times,tracks,labels,refs)
        _,scores,_ = run([ref])
        self.assertEqual([r["method"] for r in scores],["same_id","visual"])
        self.assertEqual([r["v23"] for r in scores],[20.,1.])
        s = ev.summary("all","same_id","ordinary","under75",scores)
        self.assertEqual((s["n"],s["v22_within20"],s["v23_within20"]),(1,0,1))
        with self.assertRaises(ValueError):
            run([])
        with self.assertRaises(ValueError):
            run([dict(ref,target=37)])
        for v in ev.VERSIONS:
            tracks[v][1]["gap"]="1"
        self.assertEqual(len(run([ref])[1]),1)
        self.assertEqual(run([dict(ref,status="unclear",x="",y="")])[1],[])
        tracks["v23"][0]["x1"]="99"
        with self.assertRaises(ValueError):
            run([ref])

    def test_grid_forecasts_cannot_be_changed_or_assigned_to_v15(self):
        r = observation(identity=-1)
        scores = [ev.compare("w",r,r,(100,300),"visual",36)]
        self.assertEqual(ev.summary("all","visual","grid","all",scores)["v15_median"],"")
        with self.assertRaises(ValueError):
            ev.verified_tracks(dict(v15=[],v22=[r],v23=[dict(r,pred_x="155")]))


if __name__=="__main__":
    unittest.main()
