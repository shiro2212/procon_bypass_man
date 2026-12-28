"""Offline, synthetic trial distributions only."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d2"))
import point_benchmark as bench


def rows():
    return [dict(trial=code, count=12 if abs(px) == 60 else 6, end="timeout", reason="",
                 duration_ms=160 if abs(px) == 60 else 80, stop_to_last_ms=90,
                 endpoint_px=abs(px), sync_half_ms=1)
            for code, px in zip(bench.CODES, bench.PLAN)]


class BenchmarkTest(TestCase):
    def test_distribution_and_observed_time(self):
        data = rows()
        # Mean of these long endpoints is exactly 60. Averaging them
        # before projecting would erase all endpoint errors.
        for i, endpoint in zip((4, 5, 10, 11), (50, 70, 60, 60)):
            data[i]["endpoint_px"] = endpoint
        data[0]["endpoint_px"] = 22
        with patch.object(bench, "sessions", return_value=[data]):
            text = "\n".join(bench.benchmark(["a"]))
        self.assertIn("実測 6件×160　平均絶対誤差 2.00px　平均偏り -2.00px", text)
        self.assertIn("推定 12件×80　平均絶対誤差 2.50px", text)
        self.assertIn("推定 12件×120　平均絶対誤差 3.75px", text)
        self.assertIn("5px以内 2/4", text)
        self.assertIn("組ごとの差の中央値 +80.0ms", text)
        self.assertIn("換算倍率を0.90倍", text)

    def test_same_direction_and_round_only(self):
        data = rows()
        # Only first round left survives. Right anchor never applies to it.
        data[0]["end"] = "release"
        data[2]["sync_half_ms"] = 2.1
        data[4]["endpoint_px"] = 74
        data[5]["endpoint_px"] = 56
        data[10]["reason"] = "追跡不能"
        data[11]["count"] = 11
        with patch.object(bench, "sessions", return_value=[data]):
            text = "\n".join(bench.benchmark(["a"]))
        self.assertEqual(text.count("有効 1/4組"), 2)
        self.assertIn("推定 12件×80　平均絶対誤差 2.00px　平均偏り -2.00px", text)
        self.assertIn("推定 12件×120　平均絶対誤差 3.00px　平均偏り -3.00px", text)
        data[5]["endpoint_px"] = float("nan")
        with patch.object(bench, "sessions", return_value=[data]):
            self.assertEqual(bench.benchmark(["a"]).count("比較保留。"), 2)

    def test_reject_duplicate_or_wrong_session(self):
        data = dict(version=2, targets_px=bench.PLAN, pi=dict(idle_errors=0,
                    events=[dict(write_us=i+1) for i in range(12)]))
        raw = rows()
        with TemporaryDirectory() as a, TemporaryDirectory() as b, \
                patch.object(bench.latency, "replay", return_value=(raw, [])):
            for folder in (a, b):
                (Path(folder) / "timing.json").write_text(json.dumps(data))
            self.assertIn("30px　有効 4/4組", bench.benchmark([a]))
            for folders in ([], [a, a], [a, b]):
                with self.assertRaises(ValueError):
                    bench.benchmark(folders)
            raw[0]["trial"] = "C09"
            with self.assertRaises(ValueError):
                bench.benchmark([a])
            raw[0]["trial"] = "C01"
            for change in (dict(trim_test=1), dict(pi=dict(idle_errors=1)), dict(version=1)):
                (Path(a) / "timing.json").write_text(json.dumps({**data, **change}))
                with self.assertRaises(ValueError):
                    bench.benchmark([a])

    def test_separate_low_strength_replay_and_pi_screening(self):
        low = bench.low_strength
        groups = {k: [SimpleNamespace(pts=i)] for i, k in enumerate(low.IDS)}
        pi_line = "D1低強度 " + " ".join(f"{k}=12件/160ms" for k in low.IDS)

        def sample(k, frames, width):
            cmd = low.COMMAND[k]
            return dict(id=k, command=cmd, move=cmd * .325, jitter=0., reason="", trace=[])

        with patch.object(low, "read_groups", return_value=(groups, (1920, 1080))), \
                patch.object(low, "sample", side_effect=sample):
            self.assertIn("Pi件数未照合", bench.low_check("a")[0])
            result = bench.low_check("a", pi_line.replace("L02=12", "L02=10"))
            self.assertIn("Pi集計照合済み）　実測 3/4件　終点平均 26.00px", result[0])
            self.assertIn("平均絶対誤差 4.00px", result[1])
            with self.assertRaises(ValueError):
                bench.low_check("a", pi_line.replace("L20", "L12"))
            groups.pop("L20")
            with self.assertRaises(ValueError):
                bench.low_check("a")


if __name__ == "__main__":
    main()
