"""Screen-space fusion, tile geometry and no-seed search with synthetic inputs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_zoom as z

BOX = (512., 200., 546., 256.)
INK = dict(enemy=.32, own=.04, white=.02, area=.01, dark=.29, bright=.32,
           marker=False, device=False)


def views(box=BOX):
    return [z.View(z.Detection(box, score), (256, 104, size), flip)
            for size, score, flip in [(448, .22, False), (448, .14, True), (640, .13, True),
                                      (640, .07, False), (576, .10, True)]]


class ZoomTest(unittest.TestCase):
    def test_grid_has_no_full_frame_dependency_or_gutter(self):
        tiles = list(z.tiles())
        self.assertEqual(len(set(tiles)), 20)
        for x, y, w in tiles:
            self.assertTrue(0 <= x <= 1920-w and 0 <= y <= 1080-w)
        for left in range(0, 1846, 5):
            for top in range(142, 781, 5):
                self.assertTrue(any(x <= left <= x+w-75 and y <= top <= y+w-75 for x, y, w in tiles))

    def test_reverses_flip_in_local_coordinates_and_rejects_bad_outputs(self):
        detector = Mock()
        image = np.zeros((1080, 1920, 3), np.uint8)
        a = [[20, 60, 40, 90, .26, 0], [0, 60, 40, 90, .7, 0],
             [20, 60, 40, 90, .5, 1], [20, 60, 40, 90, .02, 0]]
        b = [[280, 60, 300, 90, .20, 0]]
        detector.session.run.side_effect = [[np.array([a])], [np.array([b])]]
        with patch.object(z, "tiles", return_value=[(370, 112, 640)]):
            normal, mirrored = z.scan(image, detector)
        self.assertEqual(normal.detection.box, (410, 232, 450, 292))
        self.assertEqual(normal.detection.box, mirrored.detection.box)
        self.assertEqual([normal.mirrored, mirrored.mirrored], [False, True])

    def test_malformed_inputs(self):
        with self.assertRaises(ValueError):
            z.Zoom(Mock(side=640))
        with self.assertRaises(ValueError):
            z.Zoom(Mock(side=320))(np.zeros((360, 640, 3), np.uint8), [])

    def test_candidate_cap_and_invalid_shapes(self):
        candidates = [z.Detection((i, 220, i+36, 276), .06) for i in range(50, 1400, 100)]
        self.assertEqual(z.seeds([], candidates), candidates[:6])
        self.assertEqual(z.seeds([], [z.Detection((10, 120, 20, 5), .9)]), [])
        self.assertEqual(len(z.seeds(views(), [])), 1)

    def test_no_repeated_votes_and_no_score_inflation(self):
        group, = list(z.group(views()*2))
        self.assertEqual(len(group), 5)
        self.assertAlmostEqual(z.fuse(group).score, .22)
        np.testing.assert_allclose(z.fuse(group).box, BOX)
        repeated = z.View(z.Detection((514, 200, 548, 256), .12), (100, 80, 448), False)
        np.testing.assert_allclose(z.fuse(group+[repeated]).box, BOX)

    def merge(self, base=(), candidates=None, **change):
        with patch.object(z, "features", return_value=dict(INK, **change)), \
                patch.object(z, "_teams", return_value=(30., 140.)):
            return z.merge(None, base, views() if candidates is None else candidates)

    def test_no_full_frame_candidate_is_required(self):
        found, audit = self.merge()
        self.assertEqual(len(found), 1)
        self.assertEqual(audit["added"][0]["full"], 0.)
        self.assertEqual(len(audit["checks"][0]["evidence"]), 5)
        np.testing.assert_allclose(found[0].box, BOX)

    def test_require_other_scale_and_both_orientations(self):
        for variant in (views()[:4], [views()[0]]*7,
                        [z.View(v.detection, (j, 112, 448), v.mirrored) for j, v in enumerate(views())],
                        [z.View(v.detection, (j, 112, v.tile[2]), False) for j, v in enumerate(views())]):
            self.assertFalse(self.merge(candidates=variant)[0])

    def test_appearance_and_missing_team_veto(self):
        for change in (dict(marker=True), dict(device=True), dict(own=.60),
                       dict(enemy=.08), dict(white=.17), dict(area=.10)):
            self.assertFalse(self.merge(**change)[0])
        with patch.object(z, "_teams", return_value=None):
            self.assertFalse(z.merge(None, [], views())[0])

    def test_keep_primary_hit_suppress_duplicate_and_replace_weak_only(self):
        primary = z.Detection(BOX, .15)
        weak = z.Detection(BOX, .08)
        out, audit = self.merge([weak, primary])
        self.assertEqual(out, [primary])
        self.assertEqual(audit["removed"][0]["reason"], "duplicate")
        self.assertFalse(audit["added"])
        out, audit = self.merge([weak])
        self.assertEqual(len(out), 1)
        self.assertEqual(audit["removed"][0]["reason"], "replaced")
        self.assertAlmostEqual(out[0].score, .22)

    def test_small_weak_primary_needs_crop_support(self):
        small = z.Detection(BOX, .17)
        large = z.Detection((700, 440, 750, 515), .17)
        strong = z.Detection((330, 400, 360, 450), .25)
        got, audit = self.merge([small, large, strong], [])
        self.assertEqual(set(got), {large, strong})
        self.assertEqual(audit["removed"][0]["reason"], "no_crop_support")

    def test_no_invention_of_primary_labels_for_teammate(self):
        got, audit = self.merge([z.Detection(BOX, .3)], marker=True)
        self.assertFalse(got)
        self.assertEqual(audit["removed"][0]["reason"], "teammate")


if __name__ == "__main__":
    unittest.main()
