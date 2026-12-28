"""No devices, archive, recording or labels required."""
from collections import Counter
from math import hypot
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import aim_projection as projection
from selection import Detection


def box(x, y=400, h=100, score=.90):
    return Detection(x, y, .69*h, h, score)


class AimProjectionTest(unittest.TestCase):
    def test_match_boundaries_and_both_kinds_of_ambiguity(self):
        truth = [[x, 400, 100] for x in (200, 400, 600, 620, 800)]
        boxes = [box(215, h=65), box(400), box(403), box(610), box(800, h=151)]
        pairs, stats = projection.associate(truth, boxes)
        self.assertEqual(pairs, [(truth[0], boxes[0])])
        self.assertEqual(stats, Counter(labels=5, pairs=1, ambiguous_labels=3,
                                        ambiguous_boxes=3, fp=1, fn=1))

    def test_transfer_adds_signed_bias_and_compares_against_truth(self):
        # A 1px right bias turns 36 into 37; 12 reports at -99 predict 37.125.
        rows = list(projection.project((300, 400, 100), box(301, 401), box(300)))
        self.assertEqual(len(rows), 6)
        self.assertEqual(set(projection.OFFSETS),
                         {(x, y) for x in (36, -36) for y in (-18, 0, 18)})
        for (_, dy), (old, new) in zip(projection.OFFSETS, rows):
            y = {-18: -19.33*149/160, 0: 0., 18: 33.41*86/160}[dy]
            biased_y = {-18: -19.33*141/160, 0: 0., 18: 33.41*91/160}[dy]
            self.assertAlmostEqual(old, hypot(1.125, biased_y-dy))
            self.assertAlmostEqual(new, abs(y-dy))

    def test_fit_cannot_rescue_rejections_or_activate_an_idle_axis(self):
        def right(before, after):
            return dict(zip(projection.OFFSETS, projection.project(
                (300, 400, 100), box(300, before), box(300, after))))[36, 0]
        self.assertEqual(right(405, 403), (None, None))
        self.assertEqual(right(403, 405), (0., None))
        self.assertEqual(right(404, 408), (0., None))
        self.assertEqual(right(404, 402), (0., 0.))

    def test_offline_scoring_bounds_the_fit_and_skips_low_scores(self):
        image = np.zeros((540, 960, 3), dtype=np.uint8)
        labels = {0: [[300, 400, 100]], 1: []}
        with patch.object(projection.evaluate, "read_labels", return_value=labels), \
                patch.object(projection.evaluate, "frames", return_value=[(0, image), (1, image)]), \
                patch.object(projection, "detect", side_effect=[[box(306)], [box(405, score=.69)]]) as detect, \
                patch.object(projection.geometry, "align", return_value=box(300)) as align:
            counts, rows = projection.score(None, None)
        self.assertEqual(counts["frames"], 2)
        self.assertEqual(counts["pairs"], 1)
        self.assertEqual(counts["fp"], 0)
        self.assertEqual(detect.call_args.kwargs, {"refine": True})
        self.assertEqual(align.call_args.args[0].shape, (1080, 1920, 3))
        self.assertEqual(align.call_count, 1)
        self.assertEqual(rows, list(projection.project(labels[0][0], box(306), box(302))))

    def test_placement_runs_both_modes_at_four_offsets_without_changing_source(self):
        from rehearse import chart
        image = chart(30,-19)
        before = image.copy()
        with patch.object(projection.evaluate, "read_labels", return_value={0:[[990,521,104]]}), \
                patch.object(projection.evaluate, "frames", return_value=[(0,image)]):
            rows = projection.placements(None,None)
        self.assertEqual(len(rows),4)
        self.assertTrue(all(e is not None and e<5 for row in rows for e in row))
        np.testing.assert_array_equal(before,image)
        self.assertIn("共通有効4通り",projection.placement_report(rows))
        self.assertIn("共通有効0通り",projection.placement_report([(None,1.),(3.,None)]))

    def test_missing_fit_refuses_even_when_original_is_legal(self):
        rows = list(projection.project((300,400,100),box(300),None))
        self.assertTrue(all(a is not None and b is None for a,b in rows))

    def test_reports_zero_common_cases_and_separate_rejections(self):
        text = projection.report(Counter(), [(5., 6.), (0., None), (None, None)])
        self.assertIn("共通有効1通り", text)
        self.assertIn("全体 元中心　有効2　拒否1　5px以内2件", text)
        self.assertIn("共通 元中心　有効1　拒否0　5px以内1件", text)
        self.assertIn("全体 輪郭補正　有効1　拒否2　5px以内0件", text)
        empty = projection.report(Counter(), [])
        self.assertIn("共通有効0通り", empty)
        self.assertNotIn("中央値", empty)
        self.assertIn("実機結果ではありません", empty)


if __name__ == "__main__":
    unittest.main()
