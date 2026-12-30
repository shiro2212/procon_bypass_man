"""Synthetic checks for v31 training evidence. No movies, weights or validation inputs."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_small as small
import enemy_small_track as track
from enemy_finetune import chunks
from enemy_pseudo import digest

BOX = [700, 350, 740, 416]


def hit(flip=False, score=.45, box=BOX):
    return dict(flip=flip, box=box, score=score)


def pair():
    return dict(normal=hit(), mirrored=hit(True, .30), agreement=1.)


class TrackTest(unittest.TestCase):
    def test_each_direction_terminates_at_first_break(self):
        with patch.object(track, "step", side_effect=[(BOX, 1.), None, None]) as step:
            rows = list(track.trace(lambda d: d, BOX, 11))
        self.assertEqual([r[0] for r in rows], [0, -1])
        self.assertEqual([args.args[:2] for args in step.call_args_list], [(0, -1), (-1, -2), (0, 1)])

    def test_reverse_must_recover_box_and_center(self):
        moved = [715, 350, 755, 416]
        for back in [None, moved, [700, 355, 740, 421], BOX]:
            with patch.object(track.Bridge, "advance", side_effect=[moved, back]):
                result = track.step("a", "b", BOX)
                self.assertEqual(result, (moved, 1.) if back == BOX else None)

    def measure(self, hits, full=(), tracked=BOX):
        with patch.object(track, "appearance", return_value={"enemy": .3}), \
                patch.object(track, "views", side_effect=[hits, full]):
            return track.measure(None, tracked, None, None)

    def test_require_pair_of_zoomed_boxes(self):
        self.assertEqual(self.measure([hit(), hit(True, .25)])["target"], BOX)
        for hits in [[hit()], [hit(), hit()], [hit(), hit(True, .249)],
                     [hit(score=.39), hit(True, .39)]]:
            self.assertEqual(self.measure(hits, [hit(True)])["reason"], "crop")

    def test_strict_height_limit_for_both_views_and_tracking(self):
        big = [700, 350, 740, 425]
        self.assertEqual(self.measure([hit(), hit(True, box=big)])["reason"], "size_or_overlap")
        self.assertEqual(self.measure([hit(), hit(True)], tracked=big)["reason"], "size_or_overlap")

    def test_unlabelled_enemy_veto_in_either_view(self):
        other = hit(box=[120, 400, 142, 464], score=.15)
        self.assertEqual(self.measure([hit(), hit(True)], [other])["reason"], "other_candidate")
        self.assertEqual(self.measure([hit(), hit(True), other])["reason"], "other_candidate")

    def evidence(self, offset=1, when=.02, sha="h2", cycle=.85, score=.25, reason="crop"):
        strip = [dict(offset=0, pts=0., filename="a", sha256="h1"),
                 dict(offset=offset, pts=when, filename="b", sha256=sha)]
        row = dict(offset=0, hash="h1", reason="pair", target=BOX, pair=pair())
        witness = dict(offset=offset, hash=sha, reason=reason, tracked=BOX, cycle=cycle,
                       crops=[hit(score=score)])
        run = dict(anchor="a", pivot=0, trail=[row, witness])
        return list(track.corroborated(run, strip))

    def test_distinct_nearby_frame_before_or_after(self):
        self.assertEqual(self.evidence()[0]["witness"], "b")
        self.assertEqual(self.evidence(offset=-1, when=-.025)[0]["boxes"], [BOX])
        self.assertFalse(self.evidence(when=.11))
        self.assertFalse(self.evidence(sha="h1"))
        self.assertFalse(self.evidence(score=.249))
        self.assertFalse(self.evidence(reason="refined_appearance"))

    def test_missing_frame_or_failed_cycle(self):
        with self.assertRaises(ValueError):
            self.evidence(offset=2)
        with self.assertRaises(ValueError):
            self.evidence(cycle=.799)

    def test_temporal_spacing_similarity_cap_and_old_negatives(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old = root / "images" / "a"
            old.mkdir(parents=True)

            def sample(i, brightness, directory=root):
                img = np.full((1080, 1920, 3), brightness, np.uint8)
                path = directory / f"a_{i:06d}.jpg"
                self.assertTrue(cv.imwrite(str(path), img))
                return dict(filename=path.name, sha256=digest(path), anchor="seed",
                            boxes=[], witness_score=.5, quality=1-i/100)

            negative = sample(0, 10, old)
            pool = [sample(2, 40), sample(5, 12), sample(6, 65), sample(8, 100),
                    sample(13, 64), sample(14, 130), sample(20, 210)]
            added = track.diversify(pool[::-1], [negative], root, root)
            self.assertEqual(added, [pool[2], pool[5]])
            with self.assertRaises(ValueError):
                track.diversify([dict(pool[2], sha256="wrong")], [negative], root, root)

    def test_reject_unverified_prior_before_mining(self):
        with patch.object(small, "load", return_value={"checkpoint": "old"}), \
                patch.object(small, "digest", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Changed v30 inputs"):
                small.inherited(*([Path(".")] * 8))

    def test_balanced_minibatches_use_every_selected_image(self):
        for count in range(12, 37):
            steps = (count + 2)//3
            for n in (count, 12):
                rows = list(range(n))
                parts = chunks(rows, steps)
                self.assertEqual(sum(parts, []), rows)
                self.assertTrue(all(1 <= len(p) <= 3 for p in parts))
        self.assertEqual(chunks(list(range(6)), 2), [[0, 1, 2], [3, 4, 5]])


if __name__ == "__main__":
    unittest.main()
