"""Synthetic checks for the automatic pseudo-label selection gates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_pseudo as pseudo
from enemy_track import Detection


BOX = [100, 100, 140, 180]
OTHER = [700, 100, 740, 180]


def hit(flip, score=.5, box=BOX):
    return dict(flip=flip, score=score, box=box)


class PseudoTest(unittest.TestCase):
    def eligible(self, early=None, late=None, decision=None):
        key = dict(filename="a.jpg", sha256="hash")
        row = dict(key, task_frame="1")
        base = dict(key, hold=False, uncertain=[], boxes=[BOX])
        final = dict(key, status="positive", frame=1, boxes=[BOX])
        data = [[dict(base, **(early or {}))], [dict(base, **(late or {}))],
                [dict(final, **(decision or {}))]]
        with patch.object(pseudo, "check_inputs", return_value=({}, {"a.jpg": row})), \
                patch.object(pseudo, "load", side_effect=data):
            return pseudo.eligible(*([Path(".")] * 4))

    def test_only_unchanged_unambiguous_positive_frames(self):
        self.assertEqual(self.eligible()["a.jpg"]["boxes"], [tuple(BOX)])
        for early in [dict(hold=True), dict(uncertain=[OTHER]), dict(boxes=[OTHER]), dict(boxes=[])]:
            with self.subTest(early=early):
                self.assertFalse(self.eligible(early=early))
        self.assertFalse(self.eligible(late=dict(uncertain=[OTHER])))
        self.assertFalse(self.eligible(late=dict(hold=True), decision=dict(status="hold")))
        self.assertFalse(self.eligible(dict(boxes=[]), dict(boxes=[]), dict(status="empty", boxes=[])))

    def test_broken_export_identity_or_status_stops_selection(self):
        for change in [dict(frame=True), dict(frame=2), dict(status="hold"), dict(boxes=[OTHER]),
                       dict(filename="b.jpg"), dict(sha256="stale")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.eligible(decision=change)
        with self.assertRaises(ValueError):
            self.eligible(early=dict(sha256="stale"))

    def test_views_reverse_the_mirror_and_map_each_patch_back_to_screen(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        image[:, 0] = 255
        full = Mock(return_value=[Detection((80, 120, 120, 180), .45)])
        patch_model = Mock()
        # Only the first proposal is a valid, unclipped enemy detection.
        output = np.array([[[60, 100, 140, 200, .5, 0], [0, 100, 140, 200, .6, 0],
                            [60, 100, 140, 200, .1, 1], [60, 100, 140, 200, .01, 0]]])
        patch_model.session.run.return_value = [output]
        rows = pseudo.views(image, [[940, 500, 980, 580]], full, patch_model)
        keyed = {(d["width"], d["flip"]): d["box"] for d in rows}
        self.assertEqual(len(rows), 8)
        self.assertEqual(keyed[1920, False], [80, 120, 120, 180])
        self.assertEqual(keyed[1920, True], [1800, 120, 1840, 180])
        self.assertEqual(full.call_args_list[1].args[0][0, -1, 0], 255)
        for w in (320, 576, 896):
            scale = w / 320
            for flip, dx in [(False, -100), (True, 20)]:
                np.testing.assert_allclose(keyed[w, flip], [960+dx*scale, 540-60*scale,
                                                            960+(dx+80)*scale, 540+40*scale])

    def test_only_supported_boxes_and_strongest_pair_survive(self):
        row = dict(filename="a", sha256="h", boxes=[BOX],
                   views=[hit(False, .25), hit(True, .4), hit(True, .6)])
        selected, = pseudo.select([dict(boxes=[], views=[]), row])
        self.assertEqual(selected["boxes"], [BOX])
        pair, = selected["evidence"]
        self.assertEqual(pair["mirrored"]["score"], .6)
        self.assertEqual(pair["agreement"], 1)
        self.assertTrue(pseudo.support(dict(row, views=row["views"][:2])))

    def test_reject_weak_or_disagreeing_pairs_even_with_good_individual_overlap(self):
        for views in [[hit(False), hit(False)], [hit(True), hit(False, .249)],
                      [hit(False, .39), hit(True, .39)],
                      [hit(False), hit(True, box=[110, 100, 150, 180])],
                      [hit(False), hit(True), hit(False, .25, OTHER)]]:
            with self.subTest(views=views):
                self.assertIsNone(pseudo.support(dict(boxes=[BOX], views=views)))

    def test_one_missing_or_shared_detection_rejects_the_whole_frame(self):
        row = dict(boxes=[BOX, OTHER], views=[hit(False), hit(True)])
        with self.assertRaisesRegex(ValueError, "No high-confidence"):
            pseudo.select([row])
        close = [102, 100, 142, 180]
        self.assertIsNone(pseudo.support(dict(row, boxes=[BOX, close])))
        row["views"].extend([hit(False, box=OTHER), hit(True, box=OTHER)])
        self.assertEqual(len(pseudo.support(row)), 2)


if __name__ == "__main__":
    unittest.main()
