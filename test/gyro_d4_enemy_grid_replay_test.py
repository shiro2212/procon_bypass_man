"""Replay integration for v18/v19 on moving synthetic 1080p patches."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_grid import TILES
from enemy_replay import process
from enemy_track import Detection


def frames(count=12):
    # A small moving target appears in the tile detector only. Give D4
    # repeatable internal texture for template matching and optical flow.
    rng = np.random.default_rng(19)
    texture = rng.integers(90,166,(60,44,3),dtype=np.uint8)
    texture[rng.random((60,44))<.45] = (217,43,89)
    for i in range(count):
        image = np.full((1080,1920,3),120,np.uint8)
        image[28:109,570:860] = (13,201,240)
        image[28:109,1050:1350] = (217,43,89)
        image[0,0] = i
        x = 1120+3*i
        image[330:390,x:x+44] = texture
        yield i,i/60,image


def primary(image):
    return [Detection((478,324,522,396),.65)]


def secondary(image):
    return []


class Tiles:
    def crop(self,image,rect):
        if rect not in TILES:
            return []
        i = int(image[0,0,0])
        x = 1120+3*i
        left,top,w,h = rect
        if left<x<x+44<left+w and top<330<390<top+h:
            return [Detection((x,330,x+44,390),.32+.01*i)]
        return []


def rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


class GridReplayTest(unittest.TestCase):
    def test_invalid_modes_fail_before_creating_output(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"bad"
            for mode in ("grid","compare_grid"):
                for opts in (dict(secondary=None),dict(cropper=None),dict(compare_crop=True),
                             dict(compare_scale=True),dict(compare_weak=True),dict(weak=True),
                             dict(bridge=False),dict(devices=False),dict(compare=True),
                             dict(cropper=secondary),dict(cropper=primary),
                             dict(grid=True,compare_grid=True)):
                    args = dict(secondary=secondary,cropper=Tiles())
                    args[mode] = True
                    args.update(opts)
                    with self.subTest(mode=mode,options=opts):
                        with self.assertRaises(ValueError):
                            process([],primary,out,**args)
                        self.assertFalse(out.exists())

    @patch("enemy_replay.displacement",new=lambda *args: None)
    def test_single_and_compare_preserve_tracks_and_forecasts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def run(name,**options):
                return process(frames(),primary,root/name,secondary=secondary,
                               cropper=Tiles(),**options)
            both = run("both",compare_grid=True)
            self.assertEqual(set(both),{"v18","v19"})
            for version in ("v18","v19"):
                self.assertEqual(run(version,grid=version=="v19"),both[version])
                self.assertEqual((root/version/"tracks.csv").read_bytes(),
                                 (root/"both"/(version+"-tracks.csv")).read_bytes())
                for log in ("device-vetoes","weak-starts","scale-checks","crop-checks"):
                    self.assertEqual((root/version/(log+".csv")).read_bytes(),
                                     (root/"both"/(log+".csv")).read_bytes())
            old,new = both["v18"],both["v19"]
            self.assertNotIn("grid_checks",old)
            self.assertFalse((root/"v18"/"grid-checks.csv").exists())
            self.assertGreater(old["forecasts"],0)
            self.assertGreater(old["same_id_proxy"]["pairs"],0)
            for key in ("forecasts","forecast_ids","same_id_proxy","crop_checks"):
                self.assertEqual(old[key],new[key])
            earlier = rows(root/"both"/"v18-tracks.csv")
            later = rows(root/"both"/"v19-tracks.csv")
            self.assertEqual(earlier,[r for r in later if r["source"]!="yolo-grid+d4"])
            extra = [r for r in later if r["source"]=="yolo-grid+d4"]
            self.assertTrue(extra)
            self.assertEqual(new["confirmed_boxes"]-old["confirmed_boxes"],len(extra))
            self.assertEqual(new["grid_checks"]["confirmed_boxes"],len(extra))
            self.assertEqual(len({r["id"] for r in extra}),len(extra))
            compare_log = root/"both"/"grid-checks.csv"
            self.assertEqual(compare_log.read_bytes(),(root/"v19"/"grid-checks.csv").read_bytes())
            audit = rows(compare_log)
            self.assertEqual(len(extra),len(audit))
            self.assertEqual(list(audit[0]),"frame pts id left top width height revisit_age score "
                             "previous_score previous_iou correlation older_correlation motion_px".split())
            for row,entry in zip(extra,audit):
                for key in ("frame","pts","id","score"):
                    self.assertEqual(row[key],entry[key])
                self.assertEqual(row["confirmed"],"1")
                self.assertLess(int(row["id"]),0)
                for key in ("target_pts","pred_x","pred_y"):
                    self.assertEqual(row[key],"")
                rect = tuple(int(entry[k]) for k in ("left","top","width","height"))
                self.assertIn(rect,TILES)
                i = int(entry["frame"])
                self.assertGreaterEqual(i,2)
                self.assertAlmostEqual(float(entry["score"]),.32+.01*i)
                self.assertAlmostEqual(float(entry["previous_score"]),.32+.01*(i-1))
                for key in ("previous_iou","correlation","older_correlation"):
                    self.assertGreater(float(entry[key]),.95)
                self.assertAlmostEqual(float(entry["motion_px"]),3,delta=.25)

    def test_grid_can_confirm_when_full_frame_detector_returns_nothing(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)/"both"
            reports = process(frames(5),lambda image:[],out,secondary=secondary,
                              cropper=Tiles(),compare_grid=True)
            self.assertEqual(rows(out/"v18-tracks.csv"),[])
            self.assertGreater(reports["v19"]["confirmed_boxes"],0)
            self.assertEqual(reports["v19"]["forecasts"],0)
            self.assertEqual(reports["v19"]["grid_checks"]["scan_frames"],5)


if __name__=="__main__":
    unittest.main()
