"""Check v19/v20 replay isolation on the same synthetic scene as v18/v19."""
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gyro_d4_enemy_grid_replay_test import frames, primary, rows, secondary, Tiles
from enemy_replay import main, process


class FocusReplayTest(unittest.TestCase):
    def test_invalid_modes_fail_before_creating_output(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"bad"
            for mode in ("focus","compare_focus"):
                for opts in (dict(secondary=None),dict(cropper=None),dict(compare_crop=True),
                             dict(compare_scale=True),dict(compare_weak=True),dict(weak=True),
                             dict(bridge=False),dict(devices=False),dict(compare=True),
                             dict(cropper=secondary),dict(cropper=primary),
                             dict(grid=True),dict(compare_grid=True),
                             dict(focus=True,compare_focus=True)):
                    args = dict(secondary=secondary,cropper=Tiles())
                    args[mode] = True
                    args.update(opts)
                    with self.subTest(mode=mode,options=opts):
                        with self.assertRaises(ValueError):
                            process([],primary,out,**args)
                        self.assertFalse(out.exists())

    @patch("enemy_replay.displacement",new=lambda *args: None)
    def test_compare_matches_both_standalone_searches_and_preserves_forecasts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def run(name,**options):
                return process(frames(),primary,root/name,secondary=secondary,
                               cropper=Tiles(),**options)
            both = run("both",compare_focus=True)
            self.assertEqual(set(both),{"v19","v20"})
            self.assertEqual(run("v19",grid=True),both["v19"])
            with patch("enemy_replay.GridSearch") as baseline:
                self.assertEqual(run("v20",focus=True),both["v20"])
                baseline.assert_not_called()
            for version,mode,other in (("v19","grid","focus"),("v20","focus","grid")):
                self.assertIn(mode+"_checks",both[version])
                self.assertNotIn(other+"_checks",both[version])
                self.assertFalse((root/version/(other+"-checks.csv")).exists())
                tracks = root/version/"tracks.csv"
                self.assertEqual(tracks.read_bytes(),
                                 (root/"both"/(version+"-tracks.csv")).read_bytes())
                for log in ("device-vetoes","weak-starts","scale-checks","crop-checks",mode+"-checks"):
                    self.assertEqual((root/version/(log+".csv")).read_bytes(),
                                     (root/"both"/(log+".csv")).read_bytes())
                added = [r for r in rows(tracks) if r["source"]=="yolo-grid+d4"]
                audit = rows(root/version/(mode+"-checks.csv"))
                self.assertEqual([(r["frame"],r["id"],r["score"]) for r in added],
                                 [(r["frame"],r["id"],r["score"]) for r in audit])
            self.assertGreater(both["v19"]["forecasts"],0)
            self.assertGreater(both["v19"]["grid_checks"]["confirmed_boxes"],0)
            for key in ("forecasts","forecast_ids","same_id_proxy","crop_checks"):
                self.assertEqual(both["v19"][key],both["v20"][key])
            def shared(version):
                return [r for r in rows(root/version/"tracks.csv") if r["source"]!="yolo-grid+d4"]
            self.assertEqual(shared("v19"),shared("v20"))

    def test_cli_uses_three_models_and_writes_requested_summary(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models = [root/(str(size)+".onnx") for size in (640,512,320)]
            for model in models:
                model.write_text(model.stem)
            for mode in ("--focus-weights","--compare-focus"):
                out = root/mode
                argv = ["replay","--video","sample.mp4","--out",str(out),"--weights",
                        str(models[0]),mode,str(models[1]),str(models[2])]
                with patch.object(sys,"argv",argv), redirect_stdout(io.StringIO()), \
                     patch("enemy_replay.cv.setNumThreads"), \
                     patch("enemy_replay.timestamps",return_value=[]), \
                     patch("enemy_replay.decoded",return_value=nullcontext([])), \
                     patch("enemy_replay.OnnxEnemy.load",side_effect=[
                         Mock(side=size) for size in (640,512,320)]) as load:
                    main()
                self.assertEqual([c.args[0] for c in load.call_args_list],models)
                self.assertTrue(load.call_args_list[0].kwargs["proposals"])
                summary = json.loads((out/"summary.json").read_text())
                if mode=="--compare-focus":
                    self.assertEqual(set(summary),{"v19","v20"})
                    self.assertIn("grid_checks",summary["v19"])
                    summary = summary["v20"]
                self.assertIn("focus_checks",summary)


if __name__=="__main__":
    unittest.main()
