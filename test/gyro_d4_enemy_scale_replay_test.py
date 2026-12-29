"""Secondary ONNX coordinates and v16/v17 comparisons on synthetic inputs."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_io import OnnxEnemy
from enemy_replay import process
from enemy_track import Detection


def session_for(side):
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(shape=[1,3,side,side],name="rgb",type="tensor(float)")]
    session.get_outputs.return_value = [SimpleNamespace(shape=[1,300,6])]
    session.get_modelmeta.return_value.custom_metadata_map = {
        "task":"detect","names":"{0: 'enemy'}","end2end":"True"}
    return session


class ScaleReplayTest(unittest.TestCase):
    def test_secondary_512_and_primary_640_share_screen_coordinates(self):
        image = np.full((1080,1920,3),(25,120,240),np.uint8)
        for side,pad,coords in ((512,112,(32,144,128,208)),(640,140,(40,180,160,260))):
            with self.subTest(side=side):
                session = session_for(side)
                session.run.return_value = [np.float32([[[*coords,.75,0]]])]
                model = OnnxEnemy(session,secondary=True) if side==512 else OnnxEnemy(session)
                result, = model(image)
                np.testing.assert_allclose(result.box,(120,120,480,360),atol=.001)
                self.assertAlmostEqual(result.score,.75)
                session.run.assert_called_once()
                blob = session.run.call_args.args[1]["rgb"]
                self.assertEqual(blob.shape,(1,3,side,side))
                np.testing.assert_allclose(255*blob[0,:,pad-1,30],114,atol=.001)
                np.testing.assert_allclose(255*blob[0,:,pad,30],[240,120,25],atol=.001)

    def test_primary_still_requires_640(self):
        with self.assertRaises(ValueError):
            OnnxEnemy(session_for(512))

    @patch("enemy_replay.displacement",return_value=None)
    def test_one_pass_matches_each_version_and_skips_secondary_without_hud(self,flow):
        def frames():
            for i in range(10):
                image = np.full((1080,1920,3),104,np.uint8)
                image[:140] = 0
                image[0,0] = i
                yield i,i/60,image

        strong = Detection((478,324,522,396),.65)
        weak = Detection((780,310,825,380),.08)
        primary = Mock(return_value=[strong,weak])
        secondary = Mock(return_value=[Detection(weak.box,.85)])
        with TemporaryDirectory() as path:
            root = Path(path)
            trial = root/"both"
            reports = process(frames(),primary,trial,secondary=secondary,compare_scale=True)
            self.assertEqual(primary.call_count,10)
            self.assertEqual(set(reports),{"v16","v17"})
            self.assertEqual(reports["v16"]["confirmed_boxes"],8)
            self.assertEqual(reports["v16"]["forecasts"],6)
            for key,opts in (("v16",dict(weak=True)),("v17",dict(secondary=secondary))):
                primary.reset_mock()
                single = root/key
                self.assertEqual(process(frames(),primary,single,**opts),reports[key])
                self.assertEqual(primary.call_count,10)
                self.assertEqual((single/"tracks.csv").read_bytes(),
                                 (trial/f"{key}-tracks.csv").read_bytes())
            secondary.assert_not_called()
            self.assertEqual((trial/"v16-tracks.csv").read_bytes(),
                             (trial/"v17-tracks.csv").read_bytes())
            self.assertFalse((root/"v16"/"scale-checks.csv").exists())
            for folder in (trial,root/"v17"):
                with (folder/"scale-checks.csv").open(newline="") as file:
                    rows = csv.DictReader(file)
                    self.assertTrue(rows.fieldnames)
                    self.assertEqual(list(rows),[])

    def test_rejects_missing_secondary_and_conflicting_modes_before_output(self):
        secondary = Mock(return_value=[])
        with TemporaryDirectory() as folder:
            out = Path(folder)/"new"
            with self.assertRaises(ValueError):
                process([],None,out,compare_scale=True)
            self.assertFalse(out.exists())
            for compare in (False,True):
                for opts in (dict(weak=True),dict(compare_weak=True),dict(compare=True),
                             dict(bridge=False),dict(devices=False)):
                    with self.subTest(compare_scale=compare,options=opts):
                        with self.assertRaises(ValueError):
                            process([],None,out,secondary=secondary,compare_scale=compare,**opts)
                        self.assertFalse(out.exists())
            secondary.assert_not_called()


if __name__=="__main__":
    unittest.main()
