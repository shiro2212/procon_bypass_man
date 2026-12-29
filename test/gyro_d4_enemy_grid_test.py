"""Unit tests for candidate-independent search with synthetic pixels."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_grid import GridSearch, TILES, tile_at, _accept, _Evidence, _inside
from enemy_io import OnnxEnemy
from enemy_track import Detection


def example():
    d = Detection((1040,380,1078,439),.12)
    return _Evidence(d,TILES[2],d,.85,.82,.78,5.,(.3,.04,.1,.02,.05,.4),d.box,0)


class GridTest(unittest.TestCase):
    def test_playfield_coverage_without_one_second_lock(self):
        self.assertEqual(len(TILES),5)
        for n in range(25):
            self.assertEqual({tile_at(5*n+j) for j in range(5)},set(TILES))
        self.assertEqual({tile_at(n*60) for n in range(5)},set(TILES))
        for x in range(4,1920-4):
            self.assertTrue(any(left<=x<left+w for left,_,w,_ in TILES))
        self.assertTrue(_inside(example().item,TILES[2]))
        self.assertFalse(_inside(Detection((672,300,730,357),.3),TILES[2]))

    def test_zoom_576_inverts_resize_and_offset(self):
        session = SimpleNamespace(
            get_inputs=lambda:[SimpleNamespace(name="input",shape=[1,3,320,320],
                                               type="tensor(float)")],
            get_outputs=lambda:[SimpleNamespace(shape=[1,300,6])],
            get_modelmeta=lambda:SimpleNamespace(custom_metadata_map={
                "task":"detect","names":"{0:'enemy'}","end2end":"True"}),
            run=lambda *_:[np.float32([[[10,20,40,60,.27,0]]])])
        model = OnnxEnemy(session,secondary=True)
        d, = model.crop(np.zeros((1080,1920,3),np.uint8),TILES[-1])
        np.testing.assert_allclose(d.box,(1362,148,1416,220))

    def test_both_d4_steps_and_prior_agreement_are_required(self):
        e = example()
        self.assertTrue(_accept(e))
        for opts in (dict(corr=.60),dict(older_corr=.61),dict(overlap=.25),dict(shift=.1)):
            self.assertFalse(_accept(replace(e,**opts)))

    def test_two_weak_hits_must_be_a_strict_revisit(self):
        e = example()
        d = replace(e.item,score=.04)
        weak = replace(e,item=d,prior=d)
        self.assertFalse(_accept(weak))
        self.assertTrue(_accept(replace(weak,age=2)))
        self.assertFalse(_accept(replace(weak,age=2,overlap=.55)))
        self.assertFalse(_accept(replace(weak,age=2,older_corr=.78)))

    def test_marker_ink_and_dark_background_rejection(self):
        e = example()
        for colors in ((.18,.12,.12,.07,.22,.45),(.46,.01,.01,.01,.004,.76),
                       (.21,.06,.01,0.,.4,.16),(.07,.35,.06,.01,.03,.62)):
            self.assertFalse(_accept(replace(e,colors=colors)))

    def test_reset_and_competition(self):
        im = np.full((1080,1920,3),110,np.uint8)
        g = GridSearch()
        d = example().item
        marker = SimpleNamespace(box=d.box,score=.18,confirmed=False)
        with patch("enemy_grid._teams",return_value=(20.,128.)) as teams, \
             patch.object(g,"_scan",return_value=[d]), \
             patch("enemy_grid._backtrack",return_value=None) as check:
            def step(i,t=None,*,hits=(),kept=(),blocked=(),duplicate=False):
                return g.update(i,i/60 if t is None else t,im,im,hits,kept,blocked,None,
                                duplicate=duplicate)
            step(0,hits=[d])
            step(1)
            step(2)
            self.assertIsNone(g.focus)
            check.assert_not_called()
            step(3)
            step(4)
            step(5)
            step(6)
            step(7)
            self.assertTrue(check.called)
            step(8,duplicate=True)
            self.assertIsNone(g.focus)
            self.assertIsNone(g.older)
            self.assertFalse(g.previous_tiles)
            self.assertFalse(g.history)
            for i,opts in ((13,dict(kept=[marker])),(14,dict(blocked=[marker]))):
                step(i,**opts)
                self.assertIsNone(g.focus)
            step(18)
            self.assertEqual(len(g.history),1)
            step(19,t=.6)
            self.assertEqual(len(g.history),1)
            teams.return_value = None
            step(20)
            self.assertFalse(g.history)
            self.assertFalse(g.previous_tiles)

    def test_duplicate_tile_hits_never_add_two_boxes_or_feed_the_tracker(self):
        g = GridSearch()
        e = example()
        im = np.zeros((1080,1920,3),np.uint8)
        base = []
        with patch("enemy_grid._teams",return_value=(22.,128.)), \
             patch.object(g,"_evidence",return_value=[e,replace(e,rect=TILES[3])]):
            rows,audit = g.update(1,.02,im,im,[],base,[],None)
        self.assertFalse(base)
        self.assertEqual((len(rows),len(audit)),(1,1))
        self.assertTrue(rows[0].grid_checked)
        self.assertIsNone(rows[0].prediction)
        self.assertLess(rows[0].id,-2_000_000_000)


if __name__=="__main__":
    unittest.main()
