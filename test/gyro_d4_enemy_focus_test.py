"""Adaptive scanning, prior-tile checks and isolation of the confirmation path."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gyro_d4_enemy_grid_replay_test import Tiles, frames
from gyro_d4_enemy_grid_test import example
from enemy_focus import FocusSearch, _activity
from enemy_grid import GridSearch, TILES, tile_at
from enemy_track import Detection


def scores(index=None,urgent=None):
    total,upper = dict.fromkeys(TILES,0),dict.fromkeys(TILES,0)
    if index is not None:
        total[tile_at(index)] = 400
    if urgent is not None:
        total[urgent] = upper[urgent] = 450
    return total,upper


class FocusTest(unittest.TestCase):
    def test_measure_mixed_pixels_and_ignore_solid_ink_or_own_color(self):
        image = np.full((1080,1920,3),(0,240,240),dtype=np.uint8)
        self.assertEqual(max(_activity(image,(108.,30.))[0].values()),0)
        rng = np.random.default_rng(2026)
        pixels = rng.choice([0,1,2],size=(25,48),p=[.28,.18,.54])
        colors = np.uint8([(0,240,240),(90,90,90),(150,150,150)])
        image[184:334,840:1128] = cv.resize(colors[pixels],(288,150),
                                            interpolation=cv.INTER_NEAREST)
        total,upper = _activity(image,(108.,30.))
        self.assertGreater(upper[TILES[2]],300)
        self.assertEqual(max(upper,key=upper.get),TILES[2])
        self.assertEqual(total[TILES[0]],0)
        self.assertEqual(max(_activity(image,(30.,108.))[0].values()),0)

    def test_skip_and_redirect_are_mutually_exclusive(self):
        g = FocusSearch()
        high = TILES[3]
        with patch("enemy_focus._activity",side_effect=[scores(),scores(urgent=high),
                                                        scores(2,high)]):
            self.assertEqual(g._regions(0,None,None),(TILES[0],[]))
            self.assertEqual(g._regions(1,None,None),(high,[high]))
            self.assertEqual(g._regions(2,None,None),(TILES[2],[TILES[2]]))
        self.assertEqual((g.skipped,g.redirected,g.scanned),(1,1,2))

    def test_revisit_survives_quiet_tile_and_expires_without_new_hit(self):
        g = FocusSearch()
        g.focus = 0,(1100,370)
        with patch("enemy_focus._activity",return_value=scores()):
            for i in range(1,5):
                rect,active = g._regions(i,None,None)
                self.assertCountEqual(active,TILES[2:4])
                self.assertEqual(len(active),2)
            self.assertEqual(g._regions(5,None,None)[1],[])
        self.assertIsNone(g.focus)
        self.assertEqual(g.scanned,4)

    def test_shifted_focus_can_schedule_but_not_bypass_exclusion(self):
        g = FocusSearch()
        d = example().item
        g.history.extend(([d],[]))
        g.older = object()
        with patch.object(g,"_regions",return_value=(TILES[2],[TILES[2]])), \
             patch.object(g,"_scan",return_value=[d]), \
             patch("enemy_grid._backtrack") as track:
            self.assertEqual(g._evidence(2,None,None,None,{},[],None),[])
            self.assertEqual(g.focus,(2,d.center))
            track.assert_not_called()
            g.focus = None
            g.history.append([d])
            self.assertEqual(g._evidence(3,None,None,None,{},[],None),[])
            self.assertIsNone(g.focus)

    def test_extra_crop_only_after_missing_prior_in_overlap(self):
        g = FocusSearch()
        old = example().item
        g.previous_tiles[TILES[3]] = []
        with patch.object(g,"_scan",return_value=[old]) as scan:
            for _ in range(2):
                self.assertEqual(g._prior(3,None,None,TILES[3],old),[old])
            scan.assert_called_once_with(None,None,2,TILES[2])
        self.assertEqual((g.back_checks,g.adjacent),(1,1))

    def test_unrelated_second_target_does_not_inherit_weak_revisit(self):
        g = FocusSearch()
        old = 12,(1210,403)
        d = example().item
        self.assertTrue(g._in_range(d,old))
        self.assertFalse(g._in_range(replace(d,score=.04),old))
        self.assertEqual(g._age(13,TILES[3],TILES[2],d,old),0)
        self.assertEqual(g._age(13,TILES[2],TILES[2],d,(12,d.center)),1)

    def test_weak_flash_and_shadow_guard_preserves_v19(self):
        e = example()
        weak = replace(e.item,score=.04)
        e = replace(e,item=weak,prior=weak,age=2)
        self.assertTrue(FocusSearch._valid(e))
        for bad in (replace(e,prior=Detection((1040,380,1060,409),.04)),
                    replace(e,colors=(.2,.1,0.,0.,.23,.3))):
            self.assertTrue(GridSearch._valid(bad))
            self.assertFalse(FocusSearch._valid(bad))

    def test_real_d4_flow_can_confirm_without_a_full_frame_proposal(self):
        g = FocusSearch()
        previous = None
        confirmed = []
        with patch("enemy_focus._activity",return_value=scores(urgent=TILES[2])):
            for i,t,image in frames():
                rows,audit = g.update(i,t,previous,image,[],[],[],Tiles())
                self.assertEqual(len(rows),len(audit))
                confirmed.extend(rows)
                previous = image
        self.assertTrue(confirmed)
        self.assertTrue(all(row.grid_checked and row.prediction is None for row in confirmed))
        self.assertEqual(len({r.id for r in confirmed}),len(confirmed))
        self.assertEqual(g.calls,g.frames-g.skipped+g.revisits+g.back_checks)
        g.update(i+1,t+1/60,image,image,[],[],[],Tiles(),duplicate=True)
        self.assertIsNone(g.focus)
        self.assertFalse(g.previous_tiles)
        self.assertFalse(g.history)


if __name__=="__main__":
    unittest.main()
