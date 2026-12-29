"""One-pass v15/v16 comparison and replay mode isolation on synthetic frames."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_replay import process
from enemy_track import Detection


class WeakReplayTest(unittest.TestCase):
    @patch("enemy_replay.displacement",return_value=None)
    def test_compare_matches_single_runs_without_promoting_hud(self,flow):
        def frames():
            for i in range(10):
                image = np.full((1080,1920,3),104,np.uint8)
                image[:140] = 0
                image[0,0] = i  # Distinct input frames.
                yield i,i/60,image

        strong = Detection((478,324,522,396),.65)
        hud = Detection((778,44,822,116),.08)
        detector = Mock(return_value=[strong,hud])
        with TemporaryDirectory() as path:
            root = Path(path)
            trial = root/"both"
            summary = process(frames(),detector,trial,compare_weak=True)
            self.assertEqual(detector.call_count,10)
            self.assertEqual(set(summary),{"v15","v16"})
            self.assertEqual(summary["v15"]["confirmed_boxes"],8)
            self.assertEqual(summary["v15"]["forecasts"],6)
            for key,opts in (("v15",{}),("v16",dict(weak=True))):
                folder = root/key
                result = process(frames(),detector,folder,**opts)
                self.assertEqual(result,summary[key])
                self.assertEqual((folder/"tracks.csv").read_bytes(),
                                 (trial/f"{key}-tracks.csv").read_bytes())
            self.assertEqual((trial/"v15-tracks.csv").read_bytes(),
                             (trial/"v16-tracks.csv").read_bytes())
            self.assertFalse((root/"v15"/"weak-starts.csv").exists())
            for folder in (trial,root/"v16"):
                with (folder/"weak-starts.csv").open(newline="") as file:
                    rows = csv.DictReader(file)
                    self.assertTrue(rows.fieldnames)
                    self.assertEqual(list(rows),[])

    def test_rejects_conflicting_modes_before_output(self):
        with TemporaryDirectory() as path:
            out = Path(path)/"new"
            for mode in ("weak","compare_weak"):
                for legacy in (dict(compare=True),dict(bridge=False),dict(devices=False)):
                    with self.subTest(mode=mode,legacy=legacy):
                        with self.assertRaises(ValueError):
                            process([],None,out,**{mode:True},**legacy)
                        self.assertFalse(out.exists())


if __name__=="__main__":
    unittest.main()
