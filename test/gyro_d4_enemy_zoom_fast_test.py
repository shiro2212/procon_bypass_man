"""v33 tests with synthetic images, a fake crop detector and forced completion order."""
from itertools import chain
from pathlib import Path
import sys
from threading import Event, Lock
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_zoom as ref
import enemy_zoom_fast as fast
from enemy_track import Detection


class FakeCrop:
    """Data-dependent output detects resampling before versus after mirroring."""
    side = 320
    name = "image"

    def __init__(self):
        self.session = self
        self.lock = Lock()
        self.calls = 0

    def run(self, _, inputs):
        blob = inputs["image"]
        with self.lock:
            self.calls += 1
        v = float(blob[0, 1, 27, 31])
        return [np.array([[[152, 146, 168, 174, .20 + .12*v, 0],
                           [120, 160, 151, 179, .025, 0],
                           [1, 77, 15, 93, .5, 0],
                           [140, 147, 175, 177, .8, 1],
                           [135, 170, 147, 210, .0249, 0],
                           [0, 0, 0, 0, .30, 0]]], dtype=np.float32)]


class FastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = np.random.default_rng(33).integers(0, 256, (1080, 1920, 3), np.uint8)
        cls.image.setflags(write=False)

    def test_grid_has_all_40_calls_in_original_order(self):
        model = FakeCrop()
        expected = list(ref.scan(self.image, model))
        self.assertTrue(expected)
        self.assertEqual(model.calls, 40)
        model = FakeCrop()
        found = list(chain.from_iterable(fast.grid_pair(self.image, model, t) for t in ref.tiles()))
        self.assertEqual(model.calls, 40)
        self.assertEqual(found, expected)

    def test_centered_views_are_sorted_per_location_including_clipped_regions(self):
        peaks = [Detection((x, y, x+32, y+56), .22) for x, y in
                 [(510, 211), (8, 125), (1812, 810), (150, 800), (836, 420)]]
        expected = list(ref.centered(self.image, FakeCrop(), peaks))
        jobs = list(fast.centered_jobs(peaks))
        self.assertEqual(len(jobs), 5*len(peaks))
        found = list(chain.from_iterable(fast.centered_pair(self.image, FakeCrop(), j) for j in jobs))
        self.assertTrue(expected)
        self.assertEqual(found, expected)

    def test_full_pipeline_has_equal_evidence_and_no_stale_results(self):
        detector = FakeCrop()
        before = ref.Zoom(FakeCrop())
        with fast.FastZoom(detector, 3) as after:
            for image in (self.image, self.image[::-1]):
                previous = [Detection((350, 425, 377, 469), .16)]
                a, b = before(image, previous)
                c, d = after(image, previous)
                self.assertEqual(a, c)
                for row in (b, d):
                    self.assertGreater(row.pop("extra_ms"), 0.)
                self.assertEqual(b, d)
                self.assertEqual(len(previous), 1)

    def test_late_first_job_is_still_first_in_merge(self):
        finished = Event()

        def operation(_, detector, key):
            if key == 1:
                if not finished.wait(3):
                    raise AssertionError("Tasks were not concurrent")
            else:
                finished.set()
            return [key, key]

        with fast.FastZoom(FakeCrop(), 2) as zoom:
            self.assertEqual(zoom._collect(operation, self.image, [1, 2]), [1, 1, 2, 2])
        with self.assertRaises(RuntimeError):
            zoom._collect(operation, self.image, [2])

    def test_worker_failures_are_not_treated_as_no_detections(self):
        model = FakeCrop()
        model.session = Mock()
        model.session.run.side_effect = RuntimeError("inference failed")
        with fast.FastZoom(model, 2) as zoom:
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                zoom(self.image, [])

    def test_bad_configuration_and_image_are_rejected(self):
        for n in (0, -1, True, 1.0, 17):
            with self.assertRaises(ValueError):
                fast.FastZoom(FakeCrop(), n)
        with self.assertRaises(ValueError):
            fast.FastZoom(Mock(side=640))
        with fast.FastZoom(FakeCrop()) as zoom:
            with self.assertRaises(ValueError):
                zoom(self.image[:120], [])

    def test_no_network_and_no_session_before_local_model_check(self):
        with patch.object(fast, "digest", return_value="other"), \
                patch.object(fast.rt, "InferenceSession") as session:
            with self.assertRaises(ValueError):
                fast.crop_model(Path("crop.onnx"), "expected")
            session.assert_not_called()


if __name__ == "__main__":
    unittest.main()
