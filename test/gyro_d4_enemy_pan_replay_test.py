"""Replay integration for ordinary v23 forecasts alongside v22 grid tracks."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gyro_d4_enemy_follow_replay_test import Dropout
from gyro_d4_enemy_grid_replay_test import frames, primary, rows, secondary, TILES
from enemy_pan import PAN_COLUMNS
from enemy_replay import main, process


def sample():
    # Add a textured primary target so D4 can bridge a missing full-frame box.
    texture = np.random.default_rng(28).integers(20,230,(72,44,3),dtype=np.uint8)
    for i,t,image in frames(18):
        image[324:396,478:522] = texture
        yield i,t,image


def detect(image):
    return [] if int(image[0,0,0])==7 else primary(image)


class PanReplayTest(unittest.TestCase):
    def test_invalid_combinations_leave_no_outputs(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"bad"
            conflicts = [dict(secondary=None),dict(cropper=None),dict(cropper=secondary),
                         dict(cropper=primary),dict(bridge=False),dict(devices=False),
                         dict(pan=True,compare_pan=True)]
            conflicts.extend({flag:True} for flag in (
                "compare","compare_weak","weak","compare_scale","compare_crop",
                "grid","compare_grid","focus","compare_focus","follow","compare_follow",
                "motion","compare_motion"))
            for flag in ("pan","compare_pan"):
                for opts in conflicts:
                    with self.subTest(mode=flag,opts=opts):
                        args = dict(secondary=secondary,cropper=Dropout())
                        args[flag] = True
                        args.update(opts)
                        with self.assertRaises(ValueError):
                            process([],primary,out,**args)
                        self.assertFalse(out.exists())

    @patch("enemy_replay.displacement",new=lambda *args:None)
    @patch("enemy_focus._activity",return_value=(dict.fromkeys(TILES,400),dict.fromkeys(TILES,0)))
    def test_shared_tracking_and_ordinary_forecast_log(self,activity):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def run(name,**opts):
                return process(sample(),detect,root/name,secondary=secondary,
                               cropper=Dropout(),**opts)
            both = run("both",compare_pan=True)
            self.assertEqual(activity.call_count,18)
            self.assertEqual(set(both),{"v22","v23"})
            with patch("enemy_replay.PanForecast") as predictor:
                self.assertEqual(run("v22",motion=True),both["v22"])
                predictor.assert_not_called()
            self.assertEqual(run("v23",pan=True),both["v23"])
            self.assertNotIn("pan_checks",both["v22"])
            for key in ("focus_checks","follow_checks","motion_checks","forecasts","confirmed_boxes"):
                self.assertEqual(both["v22"][key],both["v23"][key])
            logs = ("motion-checks","follow-checks","focus-checks","crop-checks",
                    "scale-checks","weak-starts","device-vetoes")
            for version in both:
                self.assertEqual((root/version/"tracks.csv").read_bytes(),
                                 (root/"both"/(version+"-tracks.csv")).read_bytes())
                for name in logs:
                    self.assertEqual((root/version/(name+".csv")).read_bytes(),
                                     (root/"both"/(name+".csv")).read_bytes())
            path = root/"both"/"pan-checks.csv"
            self.assertFalse((root/"v22"/path.name).exists())
            self.assertEqual(path.read_bytes(),(root/"v23"/path.name).read_bytes())
            audit = rows(path)
            before,after = (rows(root/"both"/(v+"-tracks.csv")) for v in ("v22","v23"))
            forecasts = {r["source"] for r in before if r["pred_x"]}
            self.assertTrue({"yolo","d4","yolo-grid+d4"}<=forecasts)
            expected = []
            for a,b in zip(before,after,strict=True):
                if "grid" not in a["source"] and a["pred_x"]:
                    expected.append((a["frame"],a["pts"],a["id"],a["pred_x"],a["pred_y"],
                                     b["pred_x"],b["pred_y"]))
                    self.assertTrue(b["pred_x"] and b["pred_y"])
                    for col in ("pred_x","pred_y","caution"):
                        a.pop(col)
                        b.pop(col)
                self.assertEqual(a,b)
            self.assertEqual(len(expected),both["v23"]["pan_checks"]["forecasts"])
            self.assertEqual(list(audit[0]),["frame","pts",*PAN_COLUMNS])
            self.assertEqual([(r["frame"],r["pts"],r["id"],r["v22_x"],r["v22_y"],
                               r["v23_x"],r["v23_y"]) for r in audit],expected)

    @patch("enemy_replay.displacement",new=lambda *args:None)
    def test_render_and_csv_select_corrected_rows(self):
        def repeated():
            first = next(frames(1))[2]
            for i,t,image in frames(10):
                yield i,t,first if i==1 else image

        def update(i,t,previous,image,observations,*,duplicate):
            self.assertEqual(previous is None,i==0)
            self.assertEqual(duplicate,i==1)
            result = [replace(r,prediction=(1111.,222.),caution=True)
                      if not r.grid_checked and r.prediction else r for r in observations]
            return result,[]

        with TemporaryDirectory() as folder, patch("enemy_replay.PanForecast") as predictor, \
             patch("enemy_replay.movie"), patch("enemy_replay.render") as render:
            predictor.return_value.update.side_effect = update
            root = Path(folder)/"compare"
            process(repeated(),primary,root,secondary=secondary,cropper=Dropout(),
                    compare_pan=True,visual=True)
            self.assertEqual(predictor.return_value.update.call_count,10)
            self.assertEqual(render.call_count,10)
            self.assertTrue(any(r.prediction==(1111.,222.) for call in render.call_args_list
                                for r in call.args[1]))
            for ver in ("v22","v23"):
                forecasts = [r for r in rows(root/(ver+"-tracks.csv"))
                             if r["source"]=="yolo" and r["pred_x"]]
                self.assertTrue(forecasts)
                for r in forecasts:
                    value = r["pred_x"],r["pred_y"],r["caution"]
                    self.assertEqual(value==("1111.0","222.0","1"),ver=="v23")

    def test_cli_loads_three_models_and_selects_modes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models = [root/(str(n)+".onnx") for n in (640,512,320)]
            for model in models:
                model.write_text(model.stem)
            for mode in ("--pan-weights","--compare-pan"):
                out = root/mode
                argv = ["replay","--video","sample.mp4","--out",str(out),"--weights",
                        str(models[0]),mode,str(models[1]),str(models[2])]
                with patch.object(sys,"argv",argv), redirect_stdout(io.StringIO()), \
                     patch("enemy_replay.cv.setNumThreads"), \
                     patch("enemy_replay.timestamps",return_value=[]), \
                     patch("enemy_replay.decoded",return_value=nullcontext([])), \
                     patch("enemy_replay.OnnxEnemy.load",side_effect=[
                         Mock(side=n) for n in (640,512,320)]) as load:
                    main()
                self.assertEqual([c.args[0] for c in load.call_args_list],models)
                self.assertTrue(load.call_args_list[0].kwargs["proposals"])
                summary = json.loads((out/"summary.json").read_text())
                if mode=="--compare-pan":
                    self.assertEqual(set(summary),{"v22","v23"})
                    self.assertNotIn("pan_checks",summary["v22"])
                    summary = summary["v23"]
                self.assertIn("pan_checks",summary)
                self.assertIn("motion_checks",summary)
                self.assertIn("follow_checks",summary)
                self.assertIn("focus_checks",summary)


if __name__=="__main__":
    unittest.main()
