"""Closed-loop simulation: independent F2 authorization, original 50 ms TTL."""
import csv
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock

from gyro_d2_step_test import StepCamera, TrimLink, Shift, probes, capture, replay
from duo import Confirm, OFFSETS, TWO


class Camera(StepCamera):
    def __init__(self):
        super().__init__()
        self.first=Event()
        self.second=Event()

    def read(self,timeout):
        # Synchronize the simulated worker before advancing the camera clock.
        # The next frame confirms or disarms F2; no waits in real capture.
        if self.trials and self.frame-self.cue==32:
            if not self.first.wait(1):
                raise AssertionError("expected initial send")
            self.first.clear()
        if self.trials in TWO and self.frame-self.cue==33:
            if not self.second.wait(1):
                raise AssertionError("missing F2")
            self.second.clear()
        return super().read(timeout)


class Link(TrimLink):
    def __init__(self,cam,suppress=0):
        super().__init__(cam)
        self.suppress=suppress
        self.later={}
        self.lease={}

    def snapshot(self,initial,*,taps=False,gate=False,trim=False,duo=False):
        if initial and not duo:
            raise AssertionError()
        out=super().snapshot(initial,taps=taps,gate=gate,trim=trim)
        for i,t in self.later.items():
            if i!=self.suppress:
                out["events"][i-1].update(second_read_us=t+5000,second_write_us=t+6000,
                                           trim_stop_us=t+21000)
        return out

    def trim(self,index,direction,expiry_us):
        self.lease[index]=(direction,expiry_us)
        r=super().trim(index,direction,expiry_us)
        self.cam.first.set()
        return r

    def second(self,index,direction,expiry_us):
        if index not in TWO or index in self.later or self.lease[index]!=(direction,expiry_us):
            raise AssertionError()
        t=round((self.cam.clock()-7)*1e6)+300
        self.later[index]=t
        self.cam.second.set()
        return dict(index=index,queued=True,read_us=t,reply_us=t+100)


class Response(Shift):
    def measure(self,image):
        x,y,q=super().measure(image)
        if (self.cam.frame-self.cam.cue>40 and self.index in self.link.later
                and self.index!=self.link.suppress):
            x+=-2 if OFFSETS[self.index-1]>0 else 2
        return x,y,q


class DuoTest(unittest.TestCase):
    def test_live_and_replay(self):
        for suppress in (0,2):
            with self.subTest(suppress=suppress),tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp)
                cam=Camera()
                link=Link(cam,suppress)
                lines=capture(link,d,cam,lambda im:Response(im,cam,link),cam.tell,cam.clock,trim_duo=True)
                self.assertEqual(lines,replay(d)[1])
                self.assertEqual(set(link.sent),set(range(1,13)))
                self.assertEqual(set(link.later),{2,4,5,7,9,12})
                with (d/"duo.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),12)
                path=d/"timing.json"
                data=json.loads(path.read_text())
                data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
                path.write_text(json.dumps(data))
                rows,lines=replay(d)
                self.assertIn("短時間  比較成立 "+("5/6組" if suppress else "6/6組"),lines)
                for i,r in enumerate(rows,1):
                    self.assertEqual(r["planned"],1+int(i in TWO))
                    if i==suppress:
                        self.assertTrue(r["short_reason"])
                        self.assertEqual(r["written"],1)
                        self.assertNotIn("short_px",r)
                    else:
                        self.assertEqual(r["short_px"],2*r["planned"])
                        self.assertEqual(r["improvement_px"],2*r["planned"])
                self.assertEqual(rows[0]["short_contrast_px"],2)
                if suppress:
                    continue
                for change in (dict(expiry_us=data["second"]["P02"]["expiry_us"]+1),
                               dict(direction="R"),dict(index=1),dict(queued=False),
                               dict(frame=data["observations"]["P02"]["frame"])):
                    second=dict(data["second"],P02=dict(data["second"]["P02"],**change))
                    path.write_text(json.dumps(dict(data,second=second)))
                    with self.assertRaises(ValueError):
                        replay(d)
                for change in (dict(trim_duo=[]),dict(trim_cross=1),dict(second={}),
                               dict(trim_step_px=[-10]*12)):
                    path.write_text(json.dumps(dict(data,**change)))
                    with self.assertRaises(ValueError):
                        replay(d)
                del data["trim_duo"]
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    replay(d)

    def test_abort_without_confirmation(self):
        for why in ("stale","no_frame","not_queued","disarmed","cancel","expired","wrong_press"):
            w,cam,worker=Mock(),Mock(),Mock()
            worker.done.is_set.return_value=why=="cancel"
            worker.error=None
            worker.clock.return_value=1.051 if why=="expired" else 1.02
            cam.trim_ready.return_value=why!="stale"
            w.allows.return_value=why!="disarmed"
            guard=Confirm(w,cam,worker)
            if why!="no_frame":
                guard.latest["P02"]=(1.016,1.01)
                guard.events["P02"].set()
            guard.follow(1 if why=="wrong_press" else 2,1.,"左",
                         dict(queued=why!="not_queued",back=1.01,expiry_us=890000,direction="L"))
            worker.link.second.assert_not_called()

    def test_modes(self):
        for mode in ("trim_cross","trim_pairs","trim_step","gate_test","targets","taps","shadow","trim_test"):
            with self.assertRaises(ValueError):
                capture(None,None,None,None,None,trim_duo=True,**{mode:True})


if __name__=="__main__":
    unittest.main()
