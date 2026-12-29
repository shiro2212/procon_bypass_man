"""Compare forecasts on identical v21 tracks, including an image-only gap."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gyro_d4_enemy_follow_replay_test import Dropout
from gyro_d4_enemy_grid_replay_test import frames, primary, rows, secondary, TILES
from enemy_motion import MOTION_COLUMNS
from enemy_replay import main, process


class MotionReplayTest(unittest.TestCase):
    def test_reject_conflicts_before_creating_output(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"bad"
            conflicts = [dict(secondary=None),dict(cropper=None),dict(cropper=secondary),
                         dict(cropper=primary),dict(bridge=False),dict(devices=False),
                         dict(motion=True,compare_motion=True)]
            conflicts.extend({flag:True} for flag in (
                "compare","compare_weak","weak","compare_scale","compare_crop",
                "grid","compare_grid","focus","compare_focus","follow","compare_follow"))
            for flag in ("motion","compare_motion"):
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
    def test_shared_tracks_and_per_forecast_audit(self,activity):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def run(name,**opts):
                return process(frames(18),primary,root/name,secondary=secondary,
                               cropper=Dropout(),**opts)
            both = run("both",compare_motion=True)
            self.assertEqual(activity.call_count,18)
            self.assertEqual(set(both),{"v21","v22"})
            with patch("enemy_replay.GridMotion") as predictor:
                self.assertEqual(run("v21",follow=True),both["v21"])
                predictor.assert_not_called()
            self.assertEqual(run("v22",motion=True),both["v22"])
            self.assertIn("motion_checks",both["v22"])
            self.assertNotIn("motion_checks",both["v21"])
            for key in ("focus_checks","follow_checks","forecasts","confirmed_boxes"):
                self.assertEqual(both["v21"][key],both["v22"][key])
            logs = ("focus-checks","crop-checks","scale-checks","weak-starts",
                    "device-vetoes","follow-checks")
            for version in both:
                self.assertEqual((root/version/"tracks.csv").read_bytes(),
                                 (root/"both"/(version+"-tracks.csv")).read_bytes())
                for name in logs:
                    self.assertEqual((root/version/(name+".csv")).read_bytes(),
                                     (root/"both"/(name+".csv")).read_bytes())
            path = root/"both"/"motion-checks.csv"
            self.assertFalse((root/"v21"/path.name).exists())
            self.assertEqual(path.read_bytes(),(root/"v22"/path.name).read_bytes())
            audit = rows(path)
            before,after = (rows(root/"both"/(v+"-tracks.csv")) for v in ("v21","v22"))
            self.assertTrue(any(r["source"]=="grid-d4" for r in before))
            self.assertTrue(any(r["source"]=="yolo" and r["pred_x"] for r in before))
            expected = []
            for a,b in zip(before,after,strict=True):
                if a["source"]=="yolo-grid+d4" and a["pred_x"]:
                    expected.append((a["frame"],a["pts"],a["id"],a["pred_x"],a["pred_y"],
                                     b["pred_x"],b["pred_y"]))
                    self.assertTrue(b["pred_x"] and b["pred_y"])
                    for col in ("pred_x","pred_y","caution"):
                        a.pop(col)
                        b.pop(col)
                self.assertEqual(a,b)
            self.assertGreater(len(expected),0)
            self.assertEqual(len(expected),both["v21"]["follow_checks"]["forecasts"])
            self.assertEqual(len(expected),both["v22"]["motion_checks"]["forecasts"])
            self.assertEqual(list(audit[0]),["frame","pts",*MOTION_COLUMNS])
            self.assertEqual([(r["frame"],r["pts"],r["id"],r["v21_x"],r["v21_y"],
                               r["v22_x"],r["v22_y"]) for r in audit],expected)

    @patch("enemy_replay.displacement",new=lambda *args:None)
    @patch("enemy_focus._activity",return_value=(dict.fromkeys(TILES,400),dict.fromkeys(TILES,0)))
    def test_render_and_csv_use_v22_even_when_v21_is_also_reported(self,activity):
        # Force distinct predictions independently of the synthetic background.
        def sample():
            first = next(frames(1))[2]
            for i,t,image in frames(10):
                yield i,t,first if i==1 else image

        def update(i,t,previous,image,observations,follower,*,duplicate):
            self.assertEqual(follower.last,(i,t))
            self.assertEqual(previous is None,i==0)
            self.assertEqual(duplicate,i==1)
            result = [replace(r,prediction=(1111.,222.),caution=True)
                      if r.grid_followed and r.prediction else r for r in observations]
            return result,[]

        with TemporaryDirectory() as folder, patch("enemy_replay.GridMotion") as predictor, \
             patch("enemy_replay.movie"), patch("enemy_replay.render") as render:
            predictor.return_value.update.side_effect = update
            root = Path(folder)/"compare"
            process(sample(),primary,root,secondary=secondary,cropper=Dropout(),
                    compare_motion=True,visual=True)
            self.assertEqual(predictor.return_value.update.call_count,10)
            self.assertEqual(render.call_count,10)
            self.assertTrue(any(r.prediction==(1111.,222.) for call in render.call_args_list
                                for r in call.args[1]))
            for ver in ("v21","v22"):
                forecasts = [r for r in rows(root/(ver+"-tracks.csv"))
                             if r["source"]=="yolo-grid+d4" and r["pred_x"]]
                self.assertTrue(forecasts)
                for r in forecasts:
                    value = r["pred_x"],r["pred_y"],r["caution"]
                    self.assertEqual(value==("1111.0","222.0","1"),ver=="v22")

    def test_cli_loads_three_models_and_selects_modes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models = [root/(str(n)+".onnx") for n in (640,512,320)]
            for model in models:
                model.write_text(model.stem)
            for mode in ("--motion-weights","--compare-motion"):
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
                if mode=="--compare-motion":
                    self.assertEqual(set(summary),{"v21","v22"})
                    self.assertNotIn("motion_checks",summary["v21"])
                    summary = summary["v22"]
                self.assertIn("motion_checks",summary)
                self.assertIn("follow_checks",summary)
                self.assertIn("focus_checks",summary)


if __name__=="__main__":
    unittest.main()
