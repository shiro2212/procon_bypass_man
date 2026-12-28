"""Real D3/D2 decisions on synthetic frames and transport. No GUI, SSH or USB."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"examples"
sys.path[:0] = [str(ROOT/d) for d in ("gyro_d3","gyro_d2","gyro_d1")]
import balloon_click as click
from click_lock import History, Lock, Rim, assess, choose, find
from rehearse import chart, translate
from gyro_d2_diagnostics_test import fixture
from gyro_d2_point_test import Rig
from adaptive import AdaptiveTracker
import point


def changes(img,i):
    img[120,80] = i%255
    return img


def pick(image):
    history = History()
    for i in range(5):
        boxes = history.feed(i/60,changes(image,i))
    return boxes[0]


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)

    def test_select_inside_box_not_nearest(self):
        a = chart(-44,-19)
        a[:,960:] = chart(36,16)[:,960:]
        h = History()
        for i in range(5):
            boxes = h.feed(i/60,changes(a,i))
            if i<4:
                self.assertIsNone(choose(boxes,(906,530)))
        self.assertEqual(len(boxes),2)
        chosen = choose(boxes,(906,530))
        self.assertLess(chosen.command_target[0],-40)
        self.assertGreater(choose(boxes,(995,555)).command_target[0],30)
        self.assertIsNone(choose(boxes,(1010,700)))
        self.assertIsNone(choose(boxes+[chosen],(906,530)))
        self.assertIsNone(choose(boxes,None))
        self.assertEqual(click.render(a,boxes,True).shape,(613,832,3))

    def test_stale_frozen_moving_and_outside(self):
        image = chart(30,-19)
        h = History()
        for i in range(10):
            self.assertIsNone(choose(h.feed(i/60,image),(990,520)))
        for i in range(10,15):
            b = h.feed(i/60,changes(image,i))
        self.assertIsNotNone(choose(b,(990,520)))
        self.assertFalse(h.feed(.7,changes(image,17)))
        self.assertIsNone(choose(h.feed(.716,changes(image,18)),(990,520)))
        h = History()
        for i in range(6):
            self.assertIsNone(choose(h.feed(i/60,chart(30+3*i,-19)),(990,520)))
        self.assertEqual(pick(chart(80,0)).state,"RANGE")
        self.assertEqual(pick(chart(0,0)).state,"CENTER")
        with self.assertRaises(ValueError):
            find(image[:800])

    def test_mouse_no_double_and_no_hover_start(self):
        window = click.Window()
        a = pick(chart(30,-19))
        window.boxes = (a,)
        self.assertIsNone(click.mouse_to_frame(10,22))
        window._mouse(cv.EVENT_LBUTTONDOWN,476,272,0,None)
        self.assertIsNone(window.click)
        window.picking=True
        window._mouse(cv.EVENT_MOUSEMOVE,476,272,0,None)
        self.assertIsNone(window.click)
        window._mouse(cv.EVENT_LBUTTONDOWN,476,272,0,None)
        window._mouse(cv.EVENT_LBUTTONDOWN,450,270,0,None)
        self.assertEqual(window.click,(a,(990,521)))
        self.assertFalse(window.picking)

    def test_lock_cannot_replace_or_trim_on_obscured_center(self):
        ref = chart(30,-19)
        src = SimpleNamespace(bgr_for=lambda t: img)
        lock = Lock(pick(ref),(980,523),ref,src)
        f = SimpleNamespace(received=1.)
        img = translate(ref,30,-19)
        cv.circle(img,(960,540),12,(255,255,255),-1)
        lock(f,(30,-19),"HOLD",0)
        self.assertIsNone(lock.samples[-1][1])
        for phase,pulse in (("HOLD",60),("PRESS",0),("WAIT",None)):
            with self.assertRaises(ValueError):
                lock(f,(30,-19),phase,pulse)
        for img in (chart(-37,20),chart(8,-2),np.zeros_like(ref)):
            with self.assertRaises(ValueError):
                lock(f,(30,-19),"HOLD",0)
        with patch("click_lock.find",return_value=[lock.anchor]*2),self.assertRaises(ValueError):
            lock(f,(0,0),"HOLD",0)

    def test_rim_agrees_on_center_but_rejects_unrelated_or_shifted_image(self):
        for x,y in ((44,0),(44,-20),(60,0),(40,20),(32,16),(10,0)):
            ref = chart(x,y)
            lock = Lock(pick(ref),(960+x,540+y),ref,SimpleNamespace(bgr_for=lambda t: img))
            img = translate(ref,x,y)
            cv.circle(img,(960,540),12,(255,255,255),2)
            lock(SimpleNamespace(received=1.),(x,y),"HOLD",0)
            self.assertIsNone(lock.samples[-1][1])
            img = translate(ref,x+7,y)
            cv.circle(img,(960,540),12,(255,255,255),2)
            with self.assertRaises(ValueError):
                lock(SimpleNamespace(received=2.),(x,y),"HOLD",0)
        rim = Rim(ref,pick(ref).box)
        self.assertTrue(rim.valid)
        for j in range(15):
            rim.keep(2.705+j/60,img)
        self.assertAlmostEqual(rim.summarize(2.)["dx"],-7,delta=1.)
        self.assertIsNone(rim.locate(np.zeros_like(rim.samples[0][1])))
        self.assertIsNone(rim.summarize(1.))

    def test_assess_agreement_and_unconfirmed_trials(self):
        original = fixture(before=29,end=29,profile="precision")
        def obs(x,y):
            return dict(box=dict(x=990.,y=521.),observations=[
                (row[0][1],x,y) for row in original["rows"]])
        self.assertEqual(assess(original,obs(1.,0.))["state"],"INSIDE")
        self.assertEqual(assess(original,obs(5.5,0.))["state"],"CHECK")
        self.assertEqual(assess(original,obs(None,None))["state"],"CHECK")
        self.assertEqual(assess(fixture(startup=1),obs(1.,0.))["state"],"CHECK")
        self.assertEqual(assess(fixture(n=58),obs(1.,0.))["state"],"ABORT")
        self.assertEqual(assess(fixture(end=22),obs(8.,0.))["state"],"OUTSIDE")
        o = obs(1.,0.)
        del o["observations"][-23]
        self.assertEqual(assess(original,o)["state"],"CHECK")

    def test_cli_requires_live_and_separate_modes(self):
        with redirect_stderr(io.StringIO()):
            for argv in ([],["--preview"],["--live"],["--live","--ssh","host","--preview"]):
                with self.assertRaises(SystemExit):
                    click.main(argv)
        with patch("capture.LiveCapture") as cap,patch.object(click,"Window"), \
                patch.object(click,"select") as test,patch.object(click,"live") as live:
            click.main(["--live","--preview"])
            live.assert_not_called()
            test.assert_called_once()
            cap.assert_called_once_with(color=True)
            self.assertIsNone(test.call_args.args[-1])


class Sim(Rig):
    """Only the clock and Pi state are simulated. The video path uses actual pixels."""
    def __init__(self, mode):
        super().__init__()
        self.base = chart(30,-19)
        self.mode = mode
        self.opened = True
        self.rtt_ms = 1.1
        self.index = 0
        self.first = 1000.
        self.view = {}
        self.released = False
        self.fired = False
        self.end = (30,-19)
        self.begins = 0
        self.closed = False
        self.miss = None

    def read(self, timeout=.5, latest=False):
        pts,t,_ = super().read(timeout)
        if self.mode=="repeat" and t>=self.first+1.4:
            # The operator returns to the original view between trials.
            self.first = 1000.
            self.step = 0
        if self.step not in self.view:
            self.view[self.step] = translate(self.base,*(-v for v in self.offset()))
        self.bgr = self.view[self.step]
        if self.mode=="loss" and self.time>=self.first+.12:
            self.bgr = np.zeros_like(self.bgr)
            self.miss = self.miss or t
        if self.mode=="occluded" and self.step==6:
            cv.circle(self.bgr,(960,540),10,(255,255,255),-1)
        self.gray = cv.cvtColor(changes(self.bgr,self.n),cv.COLOR_BGR2GRAY)
        return pts,t,self.gray

    def read_color(self,**kw):
        pts,t,gray = self.read(**kw)
        return pts,t,gray,self.bgr

    def bgr_for(self,received):
        assert received == self.time
        return self.bgr

    def picker(self,image,boxes,ready,monitor):
        if self.index>=(2 if self.mode=="repeat" else 1):
            raise KeyboardInterrupt
        selected = choose(boxes,(980,510))
        if selected:
            if self.mode=="stale":
                self.time += .045
                if self.n>7:
                    raise KeyboardInterrupt
            return selected,(980,510)

    def show(self,preview=None):
        pass

    def ready(self):
        return True

    def begin_trial(self):
        self.begins += 1
        self.index += 1
        self.first = self.time+1.25
        return self.index

    def send(self,frame,i,nx,gz,ny,gy,trim):
        assert i==self.index
        return super().send(frame,1,nx,gz,ny,gy,trim)

    def close(self):
        self.opened = False
        self.closed = True

    def status(self):
        # Mirror the validated metadata in the original D2 trace.
        t = self.time-self.first
        nx,_,ny,_ = self.shot.command
        active = nx*.0134
        step = 0 if t<0 else min(nx,1+int(t/.0134))
        state = 'idle' if t<0 else 'active' if t<active else 'hold' if t<1.20 else 'release'
        if state=="active":
            step=min(step,nx-1)
        last = self.first+(step-1)*.0134 if step else None
        seen = last if state=='active' else self.time
        return dict(id=self.index if t>=0 else 0,state=state,first=self.first if step else None,
                    stop=self.first+active if t>=active else None,x=step,y=min(step,ny),
                    age=self.clock()-seen,startup=0,release=seen if state=="release" else None,
                    seen=seen,last=last,trim=self.trim,trim_time=self.trim_time)

    def experiment(self,folder,*,edges=False):
        def play(display,source,link,shot,log,factory):
            self.shot = shot
            return point.drive(source,link,shot,factory,display,log,self.clock,lambda msg:None)
        session = click.TrialLog(folder)
        with patch.object(point.Display,"run",play),patch.object(point.Display,"check",lambda ui:None), \
                redirect_stdout(io.StringIO()):
            click.series(self,self,self,AdaptiveTracker,session,clock=self.clock,edges=edges)
        return session.scores


class EndToEnd(unittest.TestCase):
    def test_two_explicit_clicks_two_distinct_trials(self):
        cv.setNumThreads(2)
        with tempfile.TemporaryDirectory() as tmp:
            rig = Sim("repeat")
            outcomes = rig.experiment(Path(tmp))
            self.assertEqual(rig.begins,2)
            self.assertEqual([s["state"] for s in outcomes],["INSIDE","INSIDE"])
            self.assertEqual(json.loads((Path(tmp)/"0002"/"balloon.json").read_text())["trial"],2)

    def test_edges_end_to_end(self):
        cv.setNumThreads(2)
        for case, verdict in (("ok","INSIDE"),("loss","ABORT"),("stale",None)):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as tmp:
                rig = Sim(case)
                trials = rig.experiment(Path(tmp),edges=True)
                self.assertTrue(rig.closed)
                if not verdict:
                    self.assertEqual((rig.begins,trials,rig.calls),(0,[],[]))
                    continue
                self.assertEqual(rig.begins,1)
                self.assertEqual([s["state"] for s in trials],[verdict],trials)
                data = json.loads((Path(tmp)/"0001"/"balloon.json").read_text())
                self.assertEqual(data["estimator"],"bounded_edges")
                self.assertIn("original",data)
                if case=="loss":
                    self.assertLess(rig.calls[-1][0],rig.miss)

    def test_full_click_to_hold_and_abort(self):
        cv.setNumThreads(2)
        for case, verdict in (("ok","INSIDE"),("loss","ABORT"),("occluded","CHECK"),("stale",None)):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as tmp:
                rig = Sim(case)
                trials = rig.experiment(Path(tmp))
                self.assertTrue(rig.closed)
                if not verdict:
                    self.assertEqual((rig.begins,trials,rig.calls),(0,[],[]))
                    continue
                self.assertEqual(rig.begins,1)
                self.assertTrue(rig.calls)
                self.assertEqual([s["state"] for s in trials],[verdict],trials)
                data = json.loads((Path(tmp)/"0001"/"balloon.json").read_text())
                self.assertEqual(data["mouse"],[980,510])
                self.assertEqual(data["score"]["state"],verdict)
                if case=="ok":
                    self.assertIsNone(data["display_diagnostic"]["relative"])
                    self.assertLess(data["display_diagnostic"]["screen"]["error"],1.)
                if case=="loss":
                    self.assertIsNone(data["display_diagnostic"])
                    self.assertLess(rig.calls[-1][0],rig.miss)
                if case=="occluded":
                    self.assertLess(trials[0]["rim"]["error"],1.)
                    self.assertIn("外周",click.describe_score(1,trials[0]))
                if case=="ok":
                    self.assertLess(trials[0]["error"],1.)
                    self.assertLess(trials[0]["estimated_error"],1.)


if __name__=="__main__":
    unittest.main()
