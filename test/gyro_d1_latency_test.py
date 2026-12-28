"""End-to-end timing replay with fake camera/clock and a local read-only worker."""
import json
from pathlib import Path
import shlex
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"examples"/"gyro_d1"))
from gyro_d1_pi_times_test import fixture, serialize
from latency_link import command, Link
from latency import capture, replay, TRIALS, Survey, main
from clock_bounds import preflight


def local_command():
    argv=command("user@host")
    return [sys.executable,*shlex.split(argv[-1])[1:]]


def probes(origin):
    start=round(origin*1e9)
    return [(x,x-7000000000+300000,x-7000000000+305000,x+800000)
            for x in range(start,start+12000000,1000000)]


class Camera:
    def __init__(self):
        self.frame=0
        self.cue=-500
        self.trials=0
        self.dropped=0
        self.events=[]
        self.messages=[]

    def clock(self):
        return 100+self.frame/60

    def tell(self,msg):
        self.messages.append(msg)
        if "▶" in msg:
            self.cue=self.frame
            trial=TRIALS[self.trials]
            # First motion at 0.4 s, USB at 0.3 s and read 0.001 s earlier.
            write=round((self.clock()+.3-7)*1e6)
            self.events.append(dict(trial=trial, read_us=write-1000,write_us=write,
                                    count=6 if trial<=10 else 12))
            self.trials+=1

    def read(self,timeout):
        self.frame+=1
        d=max(0,min(6,self.frame-self.cue-23))
        frame=np.zeros((90,160),dtype=np.uint8)
        frame[0,0]=(128-4*d if self.trials%2 else 104+4*d) if self.trials else 128
        return self.frame/60,self.clock(),frame

    def __enter__(self):return self
    def __exit__(self,*a):pass


class Tracker:
    def __init__(self,ref):
        self.x0=int(ref[0,0])

    def measure(self,image):
        return int(image[0,0])-self.x0,0,1


class FakeLink:
    def __init__(self,camera,errors=(0,0)):
        self.cam=camera
        self.errors=errors
    def probes(self,count=24):
        return probes(self.cam.clock()-.03)
    def snapshot(self,initial,*,taps=False):
        return dict(idle_errors=self.errors[0 if initial else 1],events=self.cam.events.copy(),
                    last_us=int((self.cam.clock()-7-.04)*1e6))


class LatencyTest(unittest.TestCase):
    def test_require_clean_stops_before_camera_and_cues(self):
        for taps in (False,True):
            with self.subTest(taps=taps), tempfile.TemporaryDirectory() as tmp:
                cam=Camera()
                device=MagicMock()
                link=MagicMock(wraps=FakeLink(cam,(1,1)))
                with self.assertRaisesRegex(ValueError,"1件.*Ctrl.C"):
                    capture(link,Path(tmp),device,Tracker,cam.tell,cam.clock,
                            taps=taps,require_clean=True)
                device.__enter__.assert_not_called()
                link.snapshot.assert_called_once()
                link.probes.assert_not_called()
                self.assertFalse(cam.messages)
                self.assertFalse(list(Path(tmp).iterdir()))

    def test_initial_warning_and_late_failure(self):
        for strict,counts in ((False,(1,1)),(True,(0,1)),(True,(0,0))):
            with self.subTest(errors=counts), tempfile.TemporaryDirectory() as tmp:
                cam=Camera()
                lines=capture(FakeLink(cam,counts),Path(tmp),cam,Tracker,cam.tell,cam.clock,
                              require_clean=strict)
                self.assertEqual(cam.trials,12)
                self.assertEqual("注意" in cam.messages[0],bool(counts[0]))
                self.assertEqual(any("セッション全体" in m and "保留" in m for m in lines),
                                 bool(counts[1]))
                self.assertEqual(lines,replay(Path(tmp))[1])

    def test_failure_counter_cannot_decrease(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam=Camera()
            with self.assertRaisesRegex(ValueError,"件数が開始時より減"):
                capture(FakeLink(cam,(1,0)),Path(tmp),cam,Tracker,cam.tell,cam.clock)

    def test_require_clean_only_with_live(self):
        for mode in (["--check","--ssh","user@host"],["--replay","/unused"]):
            with patch.object(sys,"argv",["latency.py","--require-clean",*mode]), \
                    patch("sys.stderr") as err, self.assertRaises(SystemExit) as ex:
                main()
            self.assertEqual(ex.exception.code,2)
            self.assertIn("--require-clean は --live",str(err.write.call_args))

    def test_command(self):
        for invalid in ("host","-oBad=foo","u@host something","u@-h","u@host:22","u@host\n","a@@host"):
            with self.assertRaises(ValueError):
                command(invalid)
        argv=command("user@host.local")
        self.assertIn("-oStrictHostKeyChecking=yes",argv)
        self.assertIn("-oClearAllForwardings=yes",argv)
        self.assertTrue(argv[-1].startswith("python3 -I -B"))
        self.assertEqual(len(shlex.split(argv[-1])),6)

    def test_worker_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            # No user data or actual SSH involved.
            root=Path(d)
            file=root/"d0-00000000"
            argv=local_command()
            argv[-1]=argv[-1].replace("stream = open_current()",f"stream = open_current({d!r})")
            records=fixture()
            with Link(argv) as link:
                self.assertLess(preflight(link.probes()),10.)
                now=time.monotonic_ns()//1000
                # Use the simulated input cadence and wait for the second snapshot.
                base=now-int(records[1][3])
                for r in records:
                    r[3:5]=[str(base+int(t)) for t in r[3:5]]
                file.write_bytes(serialize(records[:2]))
                self.assertEqual(link.snapshot(True)["events"],[])
                with file.open("ab") as f:
                    f.write(serialize(records[2:]))
                delay=int(records[-1][3])/1e6-time.monotonic()+.005
                time.sleep(max(0,delay))
                final=link.snapshot(False)
                self.assertEqual(len(final["events"]),12)
                self.assertNotIn("D0,",json.dumps(final))

    def test_no_response(self):
        with self.assertRaises(RuntimeError):
            with Link([sys.executable,"-c","pass"]):
                pass
        with self.assertRaises(ValueError):
            with Link([sys.executable,"-c","print('[]')"]):
                pass
        survey=Survey(None)
        survey.error=TimeoutError()
        with self.assertRaises(RuntimeError):
            survey.check()

    def test_capture_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            cam=Camera()
            lines=capture(FakeLink(cam),dest,cam,Tracker,cam.tell,cam.clock)
            self.assertIn("12/12",lines[0])
            self.assertEqual(sum("▶" in m for m in cam.messages),12)
            self.assertEqual(sum("■" in m for m in cam.messages),12)
            self.assertNotIn("0.4秒","".join(cam.messages))
            self.assertFalse(any(m.endswith("  待機") for m in cam.messages))
            rows,again=replay(dest)
            self.assertEqual(again,lines)
            for r in rows:
                self.assertLessEqual(abs(r["usb_to_capture_ms"]-100),r["sync_half_ms"])
                self.assertAlmostEqual(r["read_to_capture_ms"],101,delta=.3)
                self.assertEqual(r["pi_ms"],1)
            path=dest/"timing.json"
            data=json.loads(path.read_text())
            data["middle"]=probes(110)+probes(125)
            path.write_text(json.dumps(data))
            tight,_=replay(dest)
            self.assertLess(tight[5]["sync_half_ms"],rows[5]["sync_half_ms"])
            for k in ("early","shift","lost","counter","conflict","malformed"):
                wrong=json.loads(json.dumps(data))
                if k=="early":
                    event=wrong["pi"]["events"][7]
                    event["read_us"]-=500000
                    event["write_us"]-=500000
                if k=="shift": wrong["pi"]["events"][2]["trial"]=2
                if k=="lost": wrong["pi"]["events"].pop()
                if k=="counter": wrong["pi"]["events"][5]["count"]=13
                if k=="conflict": wrong["after"][5][1]+=123000000
                if k=="malformed": wrong["middle"][0][1]=0
                path.write_text(json.dumps(wrong))
                with self.assertRaises(ValueError,msg=k):
                    replay(dest)


if __name__=="__main__":
    unittest.main()
