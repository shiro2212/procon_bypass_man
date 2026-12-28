"""Repeated selection and scoring. All frames, button edges and clocks are synthetic."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gyro_d2_point_test import Rig, point, cv2
from point_link import PointError
from point_model import plan
from point_session import review, summary


class Bench(Rig):
    def __init__(self, cases, video=False):
        super().__init__(video=video)
        self.started = self.index = 0
        self.opened, self.rtt_ms = True, 1.
        self.cases = cases
        self.picks = []
        self.shown = []
        self.busy = 3
        self.click = None
        self.result = None
        self.mode = None
        self.before_begin = False

    def read(self, timeout=1., *, latest=False):
        pts,received,gray = super().read(timeout)
        return pts,received,gray

    def attach(self):
        self.started += 1
        return dict(startup=0)

    def ready(self):
        if self.busy:
            self.busy -= 1
            return False
        return True

    def show(self, preview=None):
        if preview is not None:
            label = preview[1]
            if label == "PICK":
                if self.index == len(self.cases):
                    raise KeyboardInterrupt
                self.click = self.cases[self.index][0]
                self.picks.append(self.click)
            else:
                # Even a backend that queues a click in the result or HOLD
                # screen must not start the next trial by itself.
                self.click = (-12, 0)
            if label in ("ABORT","CHECK","OUTSIDE","INSIDE"):
                self.shown.append((self.round_no, label))
                self.busy = 55
                self.first = self.time + 50
        else:
            self.click = (-30, 0)

    def begin_trial(self):
        if self.before_begin:
            self.before_begin = False
            raise ValueError("release first")
        self.target, self.mode = self.cases[self.index]
        self.index += 1
        self.end = self.target
        self.trim = 0
        self.trim_time = None
        self.cache.clear()
        self.first = self.time + (20. if self.mode == "timeout" else 1.25)
        self.limit = .15 if self.mode == "early" else 1.20
        self.loss_frames = {self.n+86} if self.mode == "drop" else set()
        if self.mode in ("trim","check"):
            self.end = (self.target[0]-7, self.target[1])
        return self.index

    def status(self):
        s = super().status()
        s['id'] *= self.index
        if self.time >= self.first+.14:
            if self.mode == "stop":
                s.update(state="aborted",abort_seq=1317,abort_event="point_stop")
            if self.mode == "disconnect":
                raise PointError("disconnected")
            if self.mode == "escape":
                raise KeyboardInterrupt
        return s

    def send(self, received, index, nx,gz,ny,gy,pulse):
        assert index == self.index and (nx,gz,ny,gy) == plan(*self.target)
        self.calls.append((index,pulse))
        if pulse and self.mode != "check":
            self.trim, self.trim_time = pulse, received+.016
        return True

    def close(self):
        self.opened = False

    def series(self, folder):
        startup = SimpleNamespace(folder=folder,step=lambda msg:None)
        def simulate(display, source, link, shot, log, factory):
            self.shot = shot
            return point.drive(source,link,shot,factory,display,log,self.clock,lambda msg:None)
        with patch.object(point.Display, "run", simulate), \
                patch.object(point.Display,"check",lambda display:None), redirect_stdout(io.StringIO()):
            point.run_series(self, self, self, startup,
                             point_tracker if self.video else self.tracker, clock=self.clock)


from adaptive import AdaptiveTracker as point_tracker


class RepeatTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        cv2.setNumThreads(2)

    def test_multiclick_synthetic_frames(self):
        bench = Bench([((32,-29),"ok"), ((-30,16),"ok"), ((0,28),"ok")],video=True)
        bench.before_begin = True
        bench.series(self.folder)
        self.assertFalse(bench.opened)
        self.assertEqual(bench.shown,[(1,"INSIDE"),(2,"INSIDE"),(3,"INSIDE")])
        self.assertEqual(bench.picks,[(32,-29),(32,-29),(-30,16),(0,28)])
        session = review(self.folder, point.replay)
        self.assertIn("範囲内3回", session[0])
        self.assertEqual(session,(self.folder/"summary.txt").read_text().splitlines())
        self.assertIn("範囲内",review(self.folder/"0002",point.replay)[2])
        self.assertEqual({p.suffix for p in self.folder.rglob("*") if p.is_file()},
                         {".txt",".csv",".json"})
        with (self.folder/"trials.csv").open() as file:
            items = list(csv.DictReader(file))
        self.assertEqual([int(i["target_dx"]) for i in items], [32,-30,0])
        self.assertTrue(all(float(i["error_px"])<2 for i in items))

    def test_stop_held_early_drop_timeout_trim_and_new_id(self):
        cases = [((32,-29),"stop"), ((-30,16),"early"), ((15,10),"drop"),
                 ((6,0),"timeout"), ((30,-19),"check"), ((30,-19),"trim"),
                 ((0,28),"ok")]
        bench = Bench(cases)
        with patch("tracking.Tracker") as tracker:
            tracker.return_value.measure.return_value = (0,0,.95)
            bench.series(self.folder)
        self.assertEqual(bench.shown, list(enumerate(["ABORT"]*4+["CHECK","OUTSIDE","INSIDE"],1)))
        self.assertEqual(bench.picks,[t for t,_ in cases])
        self.assertEqual([i for i,v in bench.calls if v],[5,6])
        output = review(self.folder, point.replay)
        self.assertIn("採点2回　範囲内1回　参考1回　中断4回",output[0])
        self.assertIn("50.0%",output[1])
        failed = json.loads((self.folder/"0001"/"point.json").read_text())
        self.assertFalse(failed["complete"])
        self.assertEqual(failed["pi_abort"]["abort_event"],"point_stop")
        with self.assertRaises(ValueError):
            point.replay(failed)
        path = self.folder/"0007"/"point.json"
        data = json.loads(path.read_text())
        data["rows"][-1][1]["id"] = 6
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            review(self.folder, point.replay)

    def test_disconnect_and_escape_are_terminal(self):
        for mode in ("disconnect","escape"):
            folder=self.folder/mode
            folder.mkdir()
            bench=Bench([((30,0),mode),((0,18),"ok")])
            context=self.assertRaises(PointError) if mode=="disconnect" else nullcontext()
            with patch("tracking.Tracker") as tracker, context:
                tracker.return_value.measure.return_value = (0,0,.95)
                bench.series(folder)
            self.assertFalse(bench.opened)
            self.assertEqual(bench.picks,[(30,0)])
            self.assertIn("中断1回",review(folder,point.replay)[0])
            self.assertNotIn("範囲内率",summary([])[0])

    def test_invocation_only_in_explicit_live_pick_mode(self):
        with patch.object(point, "live") as live, redirect_stderr(io.StringIO()):
            for argv in ([], ["--pick"], ["--live","--ssh","test@pi"],
                         ["--pick","--no-window","--live","--ssh","test@pi"]):
                with self.assertRaises(SystemExit):
                    point.main([*argv,"--repeat"])
            live.assert_not_called()
            point.main(["--live","--ssh","test@pi","--pick","--repeat"])
            live.assert_called_once_with("test@pi",None,True,repeat=True,profile="standard")


if __name__ == "__main__":
    unittest.main()
