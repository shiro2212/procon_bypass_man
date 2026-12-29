"""Short optical tracking, re-acquisition and scoring without any device I/O."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_bridge import Bridge
from enemy_track import Detection, Tracker
from enemy_replay import Report, record


def box(x=500,y=360,score=.6):
    return Detection((x-22,y-36,x+22,y+36),score)


def scene(*centers,level=24):
    patch = np.random.default_rng(28).integers(20,230,(72,44,3),dtype=np.uint8)
    image = np.full((1080,1920,3),level,np.uint8)
    for x,y in centers:
        image[y-36:y+36,x-22:x+22] = patch
    return image


def seed(n=5,targets=None):
    t = Tracker()
    for i in range(n):
        t.update(i,i/60,targets or [box()])
    return t


class BridgeTest(unittest.TestCase):
    def test_flow_and_template_follow_pixels_not_velocity(self):
        image = scene((500,360))
        tracker = seed()
        for i,x,y in [(5,511,366),(6,518,367),(7,525,368)]:
            new = scene((x,y))
            row, = tracker.update(i,i/60,[],frames=(image,new))
            self.assertEqual((row.id,row.gap,row.score),(1,i-4,None))
            np.testing.assert_allclose(row.center,(x,y),atol=.8)
            self.assertEqual(record(i,i/60,row)[-1],"d4")
            self.assertEqual(row.prediction is None,i==7)
            image = new
        row, = tracker.update(8,8/60,[box(533,370)],frames=(image,scene((533,370))))
        self.assertEqual((row.id,row.gap,row.confirmed),(1,0,True))

    def test_rejects_featureless_dark_ambiguous_or_disappearing_subject(self):
        anchor = scene((500,360))
        for a,b in [(scene(),scene()),(anchor,scene()),(anchor,scene((478,360),(522,360))),
                    (anchor//8,anchor//8),(anchor,anchor//8)]:
            self.assertIsNone(Bridge().advance(a,b,box().box,(500,360)))
        hud = scene((500,86))
        self.assertIsNone(Bridge().advance(hud,hud,box(500,86).box,(500,86)))

    @patch("enemy_bridge.Bridge.advance",return_value=box().box)
    def test_limit_and_freshness(self,advance):
        for gap in range(1,5):
            t = seed()
            for i in range(gap):
                rows = t.update(5+i,(5+i)/60,[],frames=(1,2))
                self.assertEqual(len(rows),int(i<3))
            back, = t.update(5+gap,(5+gap)/60,[box()],frames=(1,2))
            self.assertEqual(back.id,1 if gap<4 else 2)
        t = seed()
        for i in (1,2):
            self.assertEqual(len(t.update(4+i,4/60+.02*i,[],frames=(1,2))),1)
        self.assertFalse(t.update(7,4/60+.060,[],frames=(1,2)))

    @patch("enemy_bridge.Bridge.advance",return_value=box().box)
    def test_no_bridge_on_missing_support_or_discontinuity(self,advance):
        for count in (1,2,3):
            self.assertFalse(seed(count).update(count,count/60,[],frames=(1,2)))
        self.assertFalse(seed().update(5,5/60,[]))
        self.assertFalse(seed().update(5,5/60,[],frames=(1,2),duplicate=True))
        self.assertFalse(seed().update(5,6/60,[],frames=(1,2)))
        self.assertFalse(seed().update(6,5/60,[],frames=(1,2)))
        advance.assert_not_called()

    @patch("enemy_bridge.Bridge.advance",return_value=box().box)
    def test_measured_candidate_has_priority_and_tie_stops(self,advance):
        t = seed()
        row, = t.update(5,5/60,[box(501)],frames=(1,2))
        self.assertEqual((row.id,row.gap),(1,0))
        rows = t.update(6,6/60,[box(480),box(522)],frames=(1,2))
        self.assertTrue(all(r.id!=1 and not r.gap for r in rows))
        advance.assert_not_called()
        t = seed(targets=[box(460),box(540)])
        self.assertFalse(t.update(5,5/60,[],frames=(1,2)))

    @patch("enemy_bridge.Bridge.advance",return_value=box().box)
    def test_no_takeover_on_conflict_veto_or_failed_image(self,advance):
        for mode in ("disagree","ally","missing","competing"):
            t = seed()
            row, = t.update(5,5/60,[],frames=(1,2))
            self.assertEqual(row.gap,1)
            other = box(537)
            candidates = [box(529)] if mode=="disagree" else [box()]
            if mode=="ally":
                candidates.append(other)
            if mode=="competing":
                candidates.append(box(535))
            advance.return_value = None if mode=="missing" else box().box
            rows = t.update(6,6/60,candidates,frames=(1,2),teammate=lambda b:b==other.box)
            self.assertTrue(rows)
            self.assertTrue(all(r.id!=1 and not r.gap for r in rows))
            advance.return_value = box().box
        self.assertFalse(seed().update(5,5/60,[],frames=(1,2),teammate=lambda b:True))

    @patch("enemy_bridge.Bridge.advance",return_value=box().box)
    def test_no_scoring_against_own_image_estimates(self,advance):
        t,report = Tracker(),Report()
        for i in range(12):
            rows = t.update(i,i/60,[] if i==10 else [box()],frames=(1,2))
            report.observe(i/60,False,rows)
        s = report.summary()
        self.assertEqual(s["same_id_proxy"]["pairs"],1)
        self.assertEqual((s["image_boxes"],s["image_runs"],s["rejoined"]),(1,1,1))
        self.assertEqual((s["rejoined_boxes"],s["measured_frames"]),(1,9))


if __name__=="__main__":
    unittest.main()
