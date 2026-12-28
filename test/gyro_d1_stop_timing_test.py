"""Offline tap timing from real D0 event formats and a synthetic capture clock."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d1"))
from gyro_d1_latency_test import Camera, FakeLink, Tracker, local_command
from gyro_d1_pi_times_test import fixture, serialize
from latency import capture, replay
from latency_link import Link
from stop_timing import at_stop


class Presses(FakeLink):
    def snapshot(self,initial,taps=False):
        data=super().snapshot(initial)
        if initial:
            if not taps:
                raise AssertionError
            return data
        for j,e in enumerate(data["events"]):
            start=e["write_us"]
            stop=start+80000
            late=j%3==0
            if late:
                stop=start+e["count"]*14000
            else:
                e["count"]=5
            release=stop+150000 if late else stop
            e.update(end="timeout" if late else "release",last_us=stop-13000,stop_us=stop,
                     release_read_us=release-900,release_us=release)
        return data


class Scaled(Tracker):
    def measure(self,frame):
        x,y,q=super().measure(frame)
        return x*.25,y,q


class StopTest(unittest.TestCase):
    def test_tap_capture(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            cam=Camera()
            result=capture(Presses(cam),folder,cam,Scaled,cam.tell,cam.clock,taps=True)
            rows,lines=replay(folder)
            self.assertIn("途中解除 8回",result[0])
            self.assertIn("上限停止 4回",result[0])
            self.assertEqual(lines,result)
            self.assertTrue((folder/"stops.csv").is_file())
            self.assertEqual(sum("すぐ離す" in m for m in cam.messages),12)
            self.assertFalse(any("■" in m or "待機中" in m for m in cam.messages))
            for r in rows:
                self.assertEqual(r["reason"],"")
                self.assertEqual(r["release_processing_ms"],.9)
                self.assertAlmostEqual(r["endpoint_px"],6)
            path=folder/"timing.json"
            orig=path.read_text()
            for bad in ("last_us","release_read_us","stop_us","release_us","end","count"):
                data=json.loads(orig)
                data["pi"]["events"][1][bad]=0
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    replay(folder)

    def test_clock_band_spans_arrival(self):
        m=dict(path=[(1.,0.),(1.017,6.),(1.034,12.)],onset=1.017,
               last=1.034,steps=2,endpoint=12.,tail=0.)
        r=at_stop(m,(.91,.915),(1.016,1.018))
        self.assertEqual((r["pending_min_px"],r["pending_max_px"]),(6.,12.))
        r=at_stop(m,(.91,.915),(1.019,1.020))
        self.assertEqual((r["pending_min_px"],r["pending_max_px"]),(6.,6.))
        with self.assertRaises(ValueError):
            at_stop(m,(1.016,1.018),(1.019,1.021))

    def test_link_reports_tap_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            argv=local_command()
            argv[-1]=argv[-1].replace("stream = open_current()",f"stream = open_current({d!r})")
            path=Path(d)/"d0-0123abcd"
            records=fixture()
            with Link(argv) as link:
                offset=time.monotonic_ns()//1000-int(records[1][3])
                for r in records:
                    r[3:5]=[str(offset+int(t)) for t in r[3:5]]
                path.write_bytes(serialize(records[:2]))
                link.snapshot(True,taps=True)
                with path.open("ab") as stream:
                    stream.write(serialize(records[2:]))
                time.sleep(max(0,int(records[-1][3])/1e6-time.monotonic()+.01))
                final=link.snapshot(False)
                for e in final["events"]:
                    self.assertEqual(e["end"],"timeout")
                    self.assertGreater(e["release_read_us"],e["stop_us"])
                    self.assertGreater(e["stop_us"],e["last_us"])


if __name__=="__main__":
    unittest.main()
