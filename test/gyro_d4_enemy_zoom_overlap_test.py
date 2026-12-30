"""Synthetic v34 layout, concurrency, evidence and validation isolation checks."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_mine
from enemy_track import Detection
import enemy_zoom_overlap as speed
import enemy_zoom_parity as replay


def node(op, source, target, domain="", **attrs):
    return SimpleNamespace(op_type=op, input=[source] if isinstance(source, str) else source,
                           output=[target], domain=domain,
                           attribute=[SimpleNamespace(name=k, i=v) for k, v in attrs.items()])


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.shapes = dict.fromkeys(("a", "b", "c"), (1, 32, 40, 40))
        self.nodes = [node("ReorderOutput", "packed", "a", speed.NCHWC, channels=32),
                      node("QuickGelu", "a", "b", "com.microsoft"),
                      node("ReorderInput", "b", "result", speed.NCHWC)]

    def test_pure_pointwise_chain(self):
        self.assertEqual(speed._bypass(self.nodes, self.shapes, set()), {0, 2})

    def test_fan_out_must_be_safe_for_every_consumer(self):
        for op in ("Reshape", "Resize", "Softmax"):
            branch = [node(op, "b", "c")]
            self.assertFalse(speed._bypass(self.nodes+branch, self.shapes, set()))
        self.assertFalse(speed._bypass(self.nodes, self.shapes, {"a"}))

    def test_unknown_dimensions_padding_or_wrong_domain(self):
        for shape in ((1, 0, 1, 1), (1, 8, 4, 4), (32, 1), (1, 16, 4, 4)):
            self.assertFalse(speed._bypass(self.nodes, dict(self.shapes, a=shape), set()))
        self.nodes[0].domain = "other"
        self.assertFalse(speed._bypass(self.nodes, self.shapes, set()))

    def test_broadcast_addition_requires_original_layout(self):
        self.nodes[1] = node("Add", ["a", "c"], "b")
        self.nodes.append(node("ReorderOutput", "z", "c", speed.NCHWC, channels=32))
        self.assertEqual(speed._bypass(self.nodes, self.shapes, set()), {0, 2, 3})
        self.shapes["c"] = (1, 32, 1, 1)
        self.assertFalse(speed._bypass(self.nodes, self.shapes, set()))

    def test_concat_on_spatial_axis_is_not_safe(self):
        self.nodes[1] = node("Concat", ["a", "a"], "b", axis=2)
        self.assertFalse(speed._bypass(self.nodes, self.shapes, set()))

    def test_reject_weight_mismatch_before_loading_session(self):
        with patch.object(speed, "digest", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "Unexpected crop"):
                speed.compact_crop(None, speed.CROP_SHA)
            with self.assertRaisesRegex(ValueError, "Unexpected full"):
                speed.full_model(None, "known")


class OverlapTest(unittest.TestCase):
    def test_independent_work_overlaps_and_submission_order_is_kept(self):
        started, release = Event(), Event()
        image = np.zeros((1080, 1920, 3), np.uint8)

        def grid(im, detector, tile):
            if tile == 0:
                started.set()
                self.assertTrue(release.wait(3))
            return [tile]

        def whole(im):
            self.assertTrue(started.wait(3))
            release.set()
            return ["original"]

        with patch.object(speed, "tiles", return_value=[0, 1, 2]), \
                patch.object(speed, "grid_pair", grid), \
                patch.object(speed, "seeds", return_value=[]) as seeds, \
                patch.object(speed, "merge", return_value=([], {})), \
                speed.OverlapZoom(Mock(side=320), 2) as zoom:
            original, found, detail = zoom(image, whole)
        seeds.assert_called_once_with([0, 1, 2], ["original"])
        self.assertEqual((original, found, detail["grid_candidates"]), (["original"], [], 3))

    def test_worker_and_main_exceptions_are_not_treated_as_empty_frames(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        with speed.OverlapZoom(Mock(side=320)) as zoom:
            with patch.object(speed, "grid_pair", side_effect=RuntimeError("crop")):
                with self.assertRaisesRegex(RuntimeError, "crop"):
                    zoom(image, Mock(return_value=[]))
            with patch.object(speed, "grid_pair", return_value=[]):
                with self.assertRaisesRegex(RuntimeError, "full"):
                    zoom(image, Mock(side_effect=RuntimeError("full")))
            with self.assertRaises(ValueError):
                zoom(image[:100], Mock())


class BenchmarkTest(unittest.TestCase):
    def methods(self):
        self.d = Detection((91., 250., 144., 316.), .34)
        self.good = ([self.d], [self.d], {"decision": True})
        return {key: (Mock(return_value=self.good), Mock(collect=Mock(return_value=[b"full"])),
                      Mock(collect=Mock(return_value=[b"crop"]*40))) for key in replay.MODELS}

    def test_alternating_pairs(self):
        for reverse, order in ((False, ("v33", "v34")), (True, ("v34", "v33"))):
            methods = self.methods()
            found, rows = replay.compare(None, methods, reverse)
            self.assertEqual(found, [self.d])
            self.assertEqual(tuple(r["model"] for r in rows), order + order[::-1])
            self.assertEqual(len({r["tensor_sha256"] for r in rows}), 1)
            self.assertEqual(len({r["sha256"] for r in rows}), 1)

    def test_raw_original_evidence_or_last_repeat_mismatch(self):
        for slot in (1, 2):
            methods = self.methods()
            methods["v34"][slot].collect.return_value[-1] = b"changed"
            with self.assertRaisesRegex(ValueError, "differ"):
                replay.compare(None, methods, False)
        for bad in (([], [self.d], self.good[2]), ([self.d], [], self.good[2]),
                    ([self.d], [self.d], {"decision": False})):
            methods = self.methods()
            methods["v33"][0].side_effect = [self.good, bad]
            with self.assertRaisesRegex(ValueError, "differ"):
                replay.compare(None, methods, False)

    def test_capture_retains_duplicates_and_resets_between_frames(self):
        raw = Mock()
        capture = replay.Capture(raw)
        for value in (2, 1, 2):
            capture.session.run.return_value = [np.array([value], np.uint8)]
            raw.session.run(None, {})
        self.assertEqual(capture.collect(), [b"\x01", b"\x02", b"\x02"])
        self.assertEqual(capture.collect(), [])

    def test_altered_manifest_fails_before_images(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in replay.SPLIT:
                (folder / name).write_text("{}")
            with self.assertRaisesRegex(ValueError, "split"):
                replay.extension_frames(folder, None)
            with self.assertRaisesRegex(ValueError, "fresh"):
                replay.benchmark(None, None, None, None, folder)

    def test_v34_validation_is_excluded_from_old_mining_path(self):
        rows = [dict(recording=f"2001010{i}-111111", bytes=str(i), role=role)
                for i, role in enumerate(["validation"]*3 + ["reserved"]*3, 1)]
        plan = dict(validation={i: r["recording"] for i, r in enumerate(rows[:3])},
                    reserved=[r["recording"] for r in rows[3:]])
        with TemporaryDirectory() as temp:
            for name, size in [("20260601-123456", 100), ("20010107-111111", 1689664691)]:
                path = Path(temp) / (name + ".mp4")
                path.touch()
                stat = list(path.stat())
                stat[6] = size
                with patch.object(Path, "stat", return_value=os.stat_result(stat)), \
                        self.assertRaisesRegex(ValueError, "Ineligible"):
                    enemy_mine.validate_sources(rows, plan, [path])


if __name__ == "__main__":
    unittest.main()
