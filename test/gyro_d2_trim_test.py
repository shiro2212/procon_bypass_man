"""No hardware. Synthetic feedback with a later plateau and a stale stream."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from gyro_d2_transport_test import GateLink
from gyro_d2_shadow_test import Camera, Scaled, probes
from capture import LiveCapture
from latency import capture, replay
from gate import forward


class TrimCamera(Camera):
    fresh=True
    def read(self,timeout):
        _,t,im=super().read(timeout)
        return t-.008,t,im

    def trim_ready(self,frame,now):
        return self.fresh and 0<=now-frame<=.025


class TrimLink(GateLink):
    def snapshot(self,initial,*,taps=False,gate=False,trim=False):
        if initial and not trim:
            raise AssertionError("live mode not selected")
        out=super().snapshot(initial,taps=taps,gate=gate)
        for i,(direction,t) in self.sent.items():
            out["events"][i-1].update(trim_stop_us=t+21000)
        return out

    def trim(self,index,direction,expiry_us):
        return super().gate(index,direction,expiry_us)

    def gate(self,*a):
        raise AssertionError("mixed protocol")


class TrimTracker(Scaled):
    def __init__(self,im,cam,link):
        super().__init__(im,cam)
        self.cam,self.link=cam,link
        self.index=cam.trials+1

    def measure(self,image):
        dx,y,q=super().measure(image)
        if self.cam.frame-self.cam.cue>42 and self.index in self.link.sent:
            # Observe two pixels toward the target. Deliberately model
            # a worse endpoint for one left movement and no change for one.
            dx+={7:-2,8:-2,9:2,10:0}[self.index]
        return dx,y,q


class Trial(unittest.TestCase):
    def test_fresh_video(self):
        camera=LiveCapture()
        self.assertFalse(camera.trim_ready(1.,1.01))
        camera._accepting=True
        camera._latest=(.99,1.)
        self.assertTrue(camera.trim_ready(1.,1.01))
        self.assertFalse(camera.trim_ready(1.,1.03))
        self.assertFalse(camera.trim_ready(1.01,1.01))
        camera._latest=(.90,1.)
        self.assertFalse(camera.trim_ready(1.,1.01))
        camera._latest=(.99,1.)
        camera.dropped=1
        self.assertFalse(camera.trim_ready(1.,1.01))
        camera.dropped=0
        camera._failed=True
        self.assertFalse(camera.trim_ready(1.,1.01))

    def test_disarmed(self):
        ack=dict(index=1,held=True,send=1.005,back=1.016,stop_us=870000,seen_us=1000000,
                 read_us=1005000,reply_us=1013000)
        link=Mock()
        for a,live in ((ack,False),(dict(ack,held=False),True),(dict(ack,back=1.051),True)):
            self.assertIsNone(forward(link,lambda:1.02,1,1.,"左",a,live_guard=lambda *a:live))
        link.trim.assert_not_called()
        link.gate.assert_not_called()

    def test_feedback(self):
        for fresh in (True,False):
            with self.subTest(fresh=fresh),tempfile.TemporaryDirectory() as tmp:
                dest=Path(tmp)
                cam=TrimCamera()
                cam.fresh=fresh
                link=TrimLink(cam)
                result=capture(link,dest,cam,lambda im:TrimTracker(im,cam,link),cam.tell,cam.clock,trim_test=True)
                self.assertEqual(result,replay(dest)[1])
                self.assertTrue((dest/"trim.csv").exists())
                self.assertEqual(set(link.sent),{7,8,9,10} if fresh else set())
                self.assertEqual(cam.trials,12)
                path=dest/"timing.json"
                data=json.loads(path.read_text())
                data["middle"]=[r for sec in range(3,41,3) for r in probes(100+sec)]
                path.write_text(json.dumps(data))
                rows,lines=replay(dest)
                if not fresh:
                    self.assertFalse(data["forward"])
                    continue
                self.assertEqual([r["delta_gz"] for r in rows[6:10]],[-60,60,60,-60])
                self.assertEqual([r.get("improvement_px") for r in rows[6:10]],[2,-2,2,0],lines)
                self.assertIn("拡大 1"," ".join(lines))
                self.assertIn("追加書込 4"," ".join(lines))
                self.assertNotIn("追加補正は未実行"," ".join(lines))
                event=data["pi"]["events"][6]
                for name,val in [("gate_dir","L"),("trim_stop_us",event["gate_write_us"]-10)]:
                    before=event[name]
                    event[name]=val
                    path.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        replay(dest)
                    event[name]=before
                del data["trim_test"]
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    replay(dest)


if __name__=="__main__":
    unittest.main()
