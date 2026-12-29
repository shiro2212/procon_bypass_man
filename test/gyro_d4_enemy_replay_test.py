"""File-only adapter and causal scoreboard on synthetic images and boxes."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_io import OnnxEnemy, source, timestamps
from enemy_replay import process, Report
from enemy_track import Detection, Tracker


def fake_model():
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(shape=[1,3,640,640],name="rgb",type="tensor(float)")]
    session.get_outputs.return_value = [SimpleNamespace(shape=[1,300,6])]
    session.get_modelmeta.return_value.custom_metadata_map = {
        "task":"detect","names":"{0: 'enemy'}","end2end":"True"}
    return session


class EnemyDetectorTest(unittest.TestCase):
    def test_colors_padding_clipping_and_classes(self):
        session = fake_model()
        session.run.return_value = [np.float32([[
            [10,130,80,240,.7,0],[-1,490,700,512,.1,0],[10,200,60,260,.02,0],
            [15,210,50,290,.8,1],[0,211,np.inf,225,.8,0]]])]
        image = np.full((1080,1920,3),(50,100,250),np.uint8)
        got = OnnxEnemy(session)(image)
        self.assertEqual([d.box for d in got],[(30,0,240,300),(0,1050,1920,1080)])
        blob = session.run.call_args.args[1]["rgb"]
        self.assertEqual(blob.shape,(1,3,640,640))
        np.testing.assert_allclose(255*blob[0,:,139,30],114,atol=.001)
        np.testing.assert_allclose(255*blob[0,:,140,30],[250,100,50],atol=.001)

    def test_rejects_incompatible_exports(self):
        for key,value in [("names","{0: 'player'}"),("task","segment"),("end2end","False")]:
            session = fake_model()
            session.get_modelmeta.return_value.custom_metadata_map[key] = value
            with self.assertRaises(ValueError):
                OnnxEnemy(session)
        session = fake_model()
        session.get_outputs.return_value[0].shape = [1,5,8400]
        with self.assertRaises(ValueError):
            OnnxEnemy(session)

    def test_recordings_only(self):
        for item in ("https://example.invalid/stream.mp4","0","/dev/null","."):
            with self.assertRaises((OSError,ValueError)):
                source(item)
        with TemporaryDirectory() as folder:
            file = Path(folder)/"file.mp4"
            file.touch()
            args = source(file)
            self.assertEqual(args[-1],str(file.resolve()))
            self.assertIn("file,pipe",args)

    @patch("enemy_io.subprocess.check_output")
    def test_presentation_time(self,probe):
        with TemporaryDirectory() as folder:
            file = Path(folder)/"movie.mov"
            file.touch()
            for pts in [[.01,.0267,.0433,.0767],[.01,.01],[0,.033,.067]]:
                probe.return_value = json.dumps({"frames":[
                    {"width":1920,"height":1080,"best_effort_timestamp_time":str(t)}
                    for t in pts]})
                if len(pts)==4:
                    self.assertEqual(timestamps(file),pts)
                    self.assertEqual(timestamps(file,2),pts[:2])
                else:
                    with self.assertRaises(ValueError):
                        timestamps(file)


def sample(i):
    return Detection((480+i*4,300,520+i*4,370),.8)


class ReplayTest(unittest.TestCase):
    def test_score_uses_time_not_frame_offset(self):
        def run(step,drop):
            report,tracker = Report(),Tracker()
            for i in range(10):
                boxes = [] if drop and i==7 else [sample(i)]
                t = i*step
                report.observe(t,False,tracker.update(i,t,boxes))
            return report.summary()["same_id_proxy"]
        self.assertEqual(run(.020,False)["pairs"],1)
        self.assertEqual(run(.020,False)["hold"]["median_px"],20.)
        self.assertEqual(run(.019,False)["pairs"],0)
        self.assertIsNone(run(.020,True)["prediction"])

    @patch("enemy_replay.displacement",return_value=(1,0))
    def test_csv_counts_no_stale_predictions_and_no_overwrite(self,flow):
        def source_frames():
            for i in range(14):
                yield i,i/60,np.full((1080,1920,3),min(i,11),np.uint8)

        with TemporaryDirectory() as folder:
            out = Path(folder)/"new"
            detector = Mock(side_effect=lambda image:[sample(int(image[0,0,0]))])
            report = process(source_frames(),detector,out)
            self.assertEqual(detector.call_count,12)
            self.assertEqual(flow.call_count,11)
            self.assertEqual(report["duplicates"],2)
            self.assertEqual(report["tracked_frames"],10)
            self.assertEqual(report["forecasts"],8)
            self.assertEqual(report["same_id_proxy"]["pairs"],2)
            self.assertEqual(report["same_id_proxy"]["improved"],2)
            with (out/"tracks.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows),12)
            self.assertEqual(rows[0]["rel_vx"],"")
            self.assertAlmostEqual(float(rows[1]["rel_vx"]),180.)
            self.assertEqual(rows[3]["pred_x"],"")
            self.assertAlmostEqual(float(rows[4]["target_pts"]),.1+4/60,places=6)
            self.assertFalse((out/"replay.mp4").exists())
            with self.assertRaises(FileExistsError):
                process([],detector,out)


if __name__=="__main__":
    unittest.main()
