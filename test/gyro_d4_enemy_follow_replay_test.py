"""Preserve raw v20 measurements while following them in v21."""
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gyro_d4_enemy_grid_replay_test import frames, primary, rows, secondary, Tiles, TILES
from enemy_follow import FOLLOW_COLUMNS
from enemy_replay import main, process


class Dropout(Tiles):
    def crop(self,image,rect):
        # One absent tile also removes the preceding match for the next frame.
        if int(image[0,0,0])==9:
            return []
        return super().crop(image,rect)


class FollowReplayTest(unittest.TestCase):
    def test_reject_conflicts_before_creating_output(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"bad"
            conflicts = [dict(secondary=None),dict(cropper=None),dict(cropper=secondary),
                         dict(cropper=primary),dict(bridge=False),dict(devices=False),
                         dict(follow=True,compare_follow=True)]
            conflicts.extend({flag:True} for flag in (
                "compare","compare_weak","weak","compare_scale","compare_crop",
                "grid","compare_grid","focus","compare_focus"))
            for flag in ("follow","compare_follow"):
                for opts in conflicts:
                    with self.subTest(mode=flag,opts=opts):
                        args = dict(secondary=secondary,cropper=Tiles())
                        args[flag] = True
                        args.update(opts)
                        with self.assertRaises(ValueError):
                            process([],primary,out,**args)
                        self.assertFalse(out.exists())

    @patch("enemy_replay.displacement",new=lambda *args:None)
    @patch("enemy_focus._activity",return_value=(dict.fromkeys(TILES,400),dict.fromkeys(TILES,0)))
    def test_compare_reuses_v20_and_preserves_standalone_results(self,activity):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def run(name,**options):
                return process(frames(18),primary,root/name,secondary=secondary,
                               cropper=Dropout(),**options)
            with patch("enemy_replay.GridSearch") as grid:
                both = run("both",compare_follow=True)
                grid.assert_not_called()
            self.assertEqual(activity.call_count,18)
            self.assertEqual(set(both),{"v20","v21"})
            with patch("enemy_replay.GridFollow") as follower:
                self.assertEqual(run("v20",focus=True),both["v20"])
                follower.assert_not_called()
            self.assertEqual(run("v21",follow=True),both["v21"])
            self.assertEqual(both["v20"]["focus_checks"],both["v21"]["focus_checks"])
            self.assertIn("follow_checks",both["v21"])
            self.assertNotIn("follow_checks",both["v20"])
            self.assertFalse((root/"v20"/"follow-checks.csv").exists())
            for ver in both:
                self.assertEqual((root/ver/"tracks.csv").read_bytes(),
                                 (root/"both"/(ver+"-tracks.csv")).read_bytes())
                for name in ("focus-checks","crop-checks","scale-checks","weak-starts","device-vetoes"):
                    self.assertEqual((root/ver/(name+".csv")).read_bytes(),
                                     (root/"both"/(name+".csv")).read_bytes())
            links = root/"both"/"follow-checks.csv"
            self.assertEqual(links.read_bytes(),(root/"v21"/links.name).read_bytes())
            self.assertEqual(links.read_text().splitlines()[0],",".join(("frame","pts",*FOLLOW_COLUMNS)))
            before,after = (rows(root/"both"/(v+"-tracks.csv")) for v in ("v20","v21"))
            def shared(data):
                return [r for r in data if r["source"] not in ("grid-d4","yolo-grid+d4")]
            self.assertEqual(shared(before),shared(after))
            self.assertTrue(any(r["pred_x"] for r in shared(before)))
            raw = [r for r in before if r["source"]=="yolo-grid+d4"]
            self.assertTrue(raw)
            self.assertEqual(len({r["id"] for r in raw}),len(raw))
            self.assertTrue(all(not r["pred_x"] for r in raw))

            audit = rows(links)
            linked = [r for r in after if r["source"] in ("grid-d4","yolo-grid+d4")]
            self.assertEqual({r["id"] for r in linked},{raw[0]["id"]})
            self.assertEqual([(r["frame"],r["id"]) for r in raw],
                             [(r["frame"],r["measurement_id"]) for r in audit if r["measurement_id"]])
            self.assertEqual([(r["frame"],r["id"],r["gap"]) for r in linked],
                             [(r["frame"],r["id"],r["gap"]) for r in audit])
            fills = [r for r in linked if r["source"]=="grid-d4"]
            self.assertEqual([int(r["frame"]) for r in fills],[9,10])
            self.assertTrue(all(not r["score"] for r in fills))
            stats = both["v21"]["follow_checks"]
            self.assertGreater(stats["links"],0)
            self.assertEqual(stats["rejoined"],1)
            self.assertEqual(stats["image_boxes"],len(fills))
            predictions = [r for r in linked if r["pred_x"]]
            self.assertGreater(stats["forecasts"],0)
            self.assertEqual(len(predictions),stats["forecasts"])
            self.assertEqual(both["v21"]["forecasts"]-both["v20"]["forecasts"],len(predictions))
            for row in predictions:
                self.assertAlmostEqual(float(row["target_pts"])-float(row["pts"]),.1,places=6)

    def test_cli_runs_both_modes_with_three_models(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            models = [root/(str(size)+".onnx") for size in (640,512,320)]
            for model in models:
                model.write_text(model.stem)
            for mode in ("--follow-weights","--compare-follow"):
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
                if mode=="--compare-follow":
                    self.assertEqual(set(summary),{"v20","v21"})
                    self.assertIn("focus_checks",summary["v20"])
                    summary = summary["v21"]
                self.assertIn("focus_checks",summary)
                self.assertIn("follow_checks",summary)


if __name__=="__main__":
    unittest.main()
