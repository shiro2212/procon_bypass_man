"""Deterministic numeric scenes and a fake read-only link. No hardware."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from gyro_d2_test import FullCamera, FullLink, Scaled
from gyro_d1_latency_test import probes
from latency import capture, replay, Survey
from measure import Frame
from shadow import check, classify, Detector, PLAN, simulate, Watch


def frames(steps=5):
    return [Frame(i/60,10+i/60,-6*min(steps,max(0,i-21)),0,1,0,i/60)
            for i in range(-48,100)]


class FakeHeld(FullLink):
    def __init__(self,cam):
        super().__init__(cam)
        self.indices = []

    def check_held(self,index):
        self.indices.append(index)
        e=self.cam.events[index-1]
        us=round(1e6*(self.cam.clock()-7))
        out=dict(index=index,held=True,seen_us=us-3500,stop_us=e["write_us"]+e["count"]*14000,
                 read_us=us,reply_us=us+100)
        self.cam.pending.set()
        return out

    def snapshot(self,initial,taps=False):
        value=super().snapshot(initial,taps)
        if not initial:
            for e in value["events"]:
                e.update(release_read_us=e["stop_us"]+500000,release_us=e["stop_us"]+501000)
        return value


class Camera(FullCamera):
    def __init__(self):
        super().__init__()
        self.pending=threading.Event()

    def read(self,timeout):
        # Give the survey thread real CPU time without advancing the synthetic
        # clock by hundreds of ms. First motion on frame 24, sixth on frame 29.
        if self.trials and self.frame-self.cue==32:
            if not self.pending.wait(1):
                raise AssertionError("missing check")
            self.pending.clear()
        return super().read(timeout)


class ShadowTest(unittest.TestCase):
    def test_prefix_and_latch(self):
        fs=frames()
        detector=Detector(36)
        answers=[detector.update(fs[:i+1],0) for i in range(48,len(fs))]
        hits=[(i,r) for i,r in enumerate(answers) if r]
        self.assertEqual(len(hits),1)
        self.assertEqual(hits[0][0],29)
        self.assertEqual(hits[0][1]["decision"],"右")
        self.assertEqual(simulate(fs,36),simulate(fs[:78]+[replace(fs[78],x=-900)],36))
        self.assertEqual(simulate(fs,24)["decision"],"左")
        self.assertEqual(classify(-5),"不要")
        self.assertEqual(classify(5),"不要")
        self.assertEqual(simulate([replace(f,x=-f.x) for f in fs],-36)["decision"],"左")

    def test_noisy_reject(self):
        self.assertIsNone(simulate(frames(2),30))
        self.assertIsNone(simulate(frames(),-30))
        for kw in [dict(method="lost"),dict(x=float("nan")),dict(y=5),dict(quality=.3),
                   dict(dropped=1),dict(received=0),dict(x=-3),dict(x=-43)]:
            f=frames()
            f[73]=replace(f[73],**kw)
            self.assertIsNone(simulate(f,30))

    def test_expired_and_released(self):
        r=dict(first=1.1,frame=1.23,at=1.24)
        a=dict(index=1,send=1.24,back=1.25,held=True,stop_us=1080000,seen_us=1230000,
               read_us=1240000,reply_us=1245000)
        def reason(ack,up=1500000):
            return check(r,ack,dict(stop_us=1080000,release_read_us=up),
                         (1.079,1.081),(.999,1.001),(up/1e6-.001,up/1e6+.001),1)
        self.assertEqual(reason(a),"")
        self.assertTrue(reason(None))
        self.assertTrue(reason(a,1249000))
        for kw in [dict(back=1.3),dict(index=2),dict(held=False),dict(stop_us=1070000),
                   dict(seen_us=1200000),dict(send=1.1)]:
            self.assertTrue(reason(dict(a,**kw)))
        f=frames()
        w=Watch(None,lambda:11.)
        for i in range(48,len(f)):
            w("P01",f[:i+1],0.)
        self.assertIn("P01",w.decisions)

    def test_network_failure(self):
        called=threading.Event()
        class Bad:
            def check_held(self,index):
                called.set()
                raise OSError()
        with self.assertRaises(RuntimeError):
            with Survey(Bad(),lambda:1.) as s:
                s.request(1,1.)
                self.assertTrue(called.wait(1.))

    def test_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            cam=Camera()
            link=FakeHeld(cam)
            saved=capture(link,dest,cam,lambda im:Scaled(im,cam),cam.tell,cam.clock,shadow=True)
            self.assertEqual(saved,replay(dest)[1])
            self.assertEqual(link.indices,list(range(1,13)))
            self.assertEqual(sum("▶" in m for m in cam.messages),12)
            self.assertEqual(sum("■" in m for m in cam.messages),12)
            self.assertTrue(any("右36px" in m for m in cam.messages))
            path=dest/"timing.json"
            d=json.loads(path.read_text())
            self.assertEqual(d["shadow_px"],list(PLAN))
            d["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
            path.write_text(json.dumps(d))
            lines=replay(dest)[1]
            # Six moving frames in every test scene. For the four long
            # commands our fake plateau is premature and must be refused.
            self.assertIn("照合有効 8/12"," ".join(lines))
            d["acks"]["P01"]["held"]=False
            path.write_text(json.dumps(d))
            self.assertIn("照合有効 7/12"," ".join(replay(dest)[1]))
            d["observations"]["P02"]["x"]=2000
            path.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                replay(dest)


if __name__=="__main__":
    unittest.main()
