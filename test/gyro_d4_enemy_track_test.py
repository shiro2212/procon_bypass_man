"""Synthetic screen detections for the offline YOLO to D4 adapter."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_track import Detection, Tracker
from forecast import damped, WINDOW


def box(x=500,score=.8,y=360):
    return Detection((x-12,y-24,x+12,y+24),score)


class EnemyTrackTest(unittest.TestCase):
    def test_inputs_and_duplicate_boxes(self):
        for low,start in ((0,.1),(.2,.1),(.1,1.01)):
            with self.assertRaises(ValueError):
                Tracker(low=low,start=start)
        for stamp in (-.1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                Tracker().update(0,stamp,[box()])
        boxes = [box(score=.4,y=374), box(), box(700,float("nan")), box(-5),
                 Detection((494,352,506,368),.2),
                 box(900,1.1), Detection((300,30,303,50),.9),
                 Detection((80,90,10,100),.8), box(1200,.049)]
        # One 17/31 IoU duplicate and one tiny nested box at the same center.
        rows = Tracker().update(0,0,boxes)
        self.assertEqual([(r.center,r.score) for r in rows],[((500,360),.8)])

    def test_confirmation_and_100ms_prediction_use_source_time(self):
        tracker = Tracker()
        history = []
        for i,t in enumerate((0,.012,.030,.050,.065,.081,.097,.115,.133,.148,.165)):
            x = 500+400*t+(i%3)
            history.append((t,*box(x).center))
            row, = tracker.update(i,t,[box(x)])
            self.assertEqual(row.confirmed,i>=2)
            self.assertEqual(row.trail,tuple(p[1:] for p in history[-WINDOW:]))
            if i<4:
                self.assertIsNone(row.prediction)
            else:
                expected = damped(history,.100)
                self.assertAlmostEqual(row.prediction[0],expected[0])
                self.assertAlmostEqual(row.prediction[1],expected[1])

    def test_weak_detections_need_recent_strong_support(self):
        tracker = Tracker()
        self.assertFalse(tracker.update(0,0,[box(score=.149)]))
        first, = tracker.update(1,.016,[box(score=.15)])
        for i in range(2,7):
            row, = tracker.update(i,.016*i,[box(score=.05)])
            self.assertEqual(row.id,first.id)
            self.assertFalse(row.confirmed)
            self.assertIsNone(row.prediction)
        self.assertEqual(tracker.update(7,.112,[box(score=.06)]),[])
        fresh, = tracker.update(8,.128,[box()])
        self.assertNotEqual(fresh.id,first.id)

    def test_two_tracks_keep_separate_paths_despite_confidence_changes(self):
        tracker = Tracker()
        for i in range(6):
            a,b = tracker.update(i,i/60,[box(300+3*i,.90 if i%2==0 else .60),
                                        box(700-3*i,.80)])
            self.assertEqual((a.center,b.center),((300+3*i,360),(700-3*i,360)))
        self.assertGreater(a.prediction[0],a.center[0])
        self.assertLess(b.prediction[0],b.center[0])
        b2, = tracker.update(6,.1,[box(682)])
        self.assertEqual(b.id,b2.id)
        self.assertIsNotNone(b2.prediction)

    def test_tie_on_either_side_breaks_association(self):
        one,two = [box()],[box(482),box(518)]
        for before,after in ((one,two),(two,one)):
            tracker = Tracker()
            ids = {r.id for r in tracker.update(0,0,before)}
            rows = tracker.update(1,.016,after)
            self.assertEqual(len(rows),len(after))
            for row in rows:
                self.assertNotIn(row.id,ids)
                self.assertEqual(row.trail,(row.center,))

    def test_implausible_jump_or_size_change_starts_fresh(self):
        for other in (box(680),Detection((480,310,520,410),.91)):
            tracker = Tracker()
            old, = tracker.update(0,0,[box()])
            new, = tracker.update(1,.016,[other])
            self.assertNotEqual(old.id,new.id)
            self.assertIsNone(new.prediction)

    def test_loss_duplicate_or_timing_gap_clears_prediction(self):
        for reason in ("lost","duplicate","index","short","long"):
            with self.subTest(reason=reason):
                tracker = Tracker()
                for i in range(5):
                    old, = tracker.update(i,i/60,[box()])
                self.assertIsNotNone(old.prediction)
                if reason in ("lost","duplicate"):
                    dup = reason=="duplicate"
                    self.assertFalse(tracker.update(5,5/60,[box()] if dup else [],duplicate=dup))
                index = 6 if reason in ("lost","duplicate","index") else 5
                stamp = {"short":.070,"long":.100,"index":5/60}.get(reason,index/60)
                new, = tracker.update(index,stamp,[box()])
                self.assertNotEqual(old.id,new.id)
                self.assertFalse(new.confirmed or new.caution)
                self.assertIsNone(new.prediction)
                self.assertEqual(new.trail,(new.center,))

    def test_background_displacement_is_diagnostic_only(self):
        def flow(x,y,h):
            self.assertEqual((x,y,h),(500,360,48))
            return (4,-1)
        tracker = Tracker()
        start, = tracker.update(0,0,[box()],background=flow)
        self.assertIsNone(start.relative)
        next_row, = tracker.update(1,.020,[box(510,y=362)],background=flow)
        self.assertEqual(next_row.relative,(300,150))
        self.assertEqual(next_row.center,(510,362))
        end, = tracker.update(2,.040,[box(520)],background=lambda *args: None)
        self.assertIsNone(end.relative)
        self.assertEqual(start.id,end.id)


if __name__=="__main__":
    unittest.main()
