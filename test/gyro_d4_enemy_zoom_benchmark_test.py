"""Protocol, identity and failure checks for the paired v32/v33 replay."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_zoom_benchmark as bench
from enemy_track import Detection

BOX = Detection((200., 260., 235., 315.), .212)
OTHER = Detection((200., 260., 235., 315.), .211)


class BenchmarkTest(unittest.TestCase):
    def test_each_frame_is_measured_from_scratch_with_counterbalanced_order(self):
        for reverse in (False, True):
            order = []

            def method(name):
                def execute(image, full):
                    self.assertEqual(full, [BOX])
                    order.append(name)
                    return [BOX], dict(extra_ms=len(order), checks=[1])
                return execute

            full = Mock(return_value=[BOX])
            methods = {name: method(name) for name in bench.MODELS}
            ticks = [start+delta for start in (100, 130, 160, 190) for delta in (0, 2, 9)]
            with patch.object(bench, "perf_counter_ns", side_effect=ticks):
                result, timing = bench.compare(None, full, methods, reverse)
            first, second = bench.MODELS[::-1] if reverse else bench.MODELS
            self.assertEqual(full.call_count, 4)
            self.assertEqual(order, [first, second, second, first])
            self.assertEqual(result, dict.fromkeys(bench.MODELS, [BOX]))
            self.assertEqual([(s["repeat"], s["position"]) for s in timing],
                             [(1, 1), (1, 2), (2, 1), (2, 2)])
            self.assertEqual(len({s["sha256"] for s in timing}), 1)
            for row in timing:
                self.assertEqual((row["full_ms"], row["zoom_ms"], row["total_ms"], row["boxes"]),
                                 (.000002, .000007, .000009, 1))

    def test_changed_scores_or_evidence_fail_even_with_identical_counts(self):
        for new in [([OTHER], {"check": 1}), ([BOX], {"check": 0})]:
            methods = dict(v32=Mock(return_value=([BOX], {"check": 1})), candidate=Mock(return_value=new))
            with self.assertRaisesRegex(ValueError, "disagree"):
                bench.compare(None, Mock(return_value=[]), methods)

    def test_check_all_four_results_not_only_first_pair(self):
        good = ([BOX], {})
        methods = dict(v32=Mock(side_effect=[good, ([OTHER], {})]), candidate=Mock(return_value=good))
        with self.assertRaisesRegex(ValueError, "disagree"):
            bench.compare(None, Mock(return_value=[]), methods)

    def test_v32_previous_tables_cannot_change_silently(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "evaluation").mkdir()
            prior = [dict(model=name, score=.212) for name in ("v31", "candidate")]
            bench.write(root / "evaluation/raw.csv", prior)
            correct = [dict(model=name, score=.212) for name in bench.MODELS]
            bench.check_previous(root, "raw", correct)
            for edited in (correct[1:], correct[:1], correct*2, [correct[0], dict(correct[1], score=.211)]):
                with self.assertRaises(ValueError):
                    bench.check_previous(root, "raw", edited)

    def test_output_must_be_new(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "fresh"):
                bench.benchmark(None, None, None, None, Path(folder))


if __name__ == "__main__":
    unittest.main()
