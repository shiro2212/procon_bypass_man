"""Exercise the single-target path entirely offline with simulated Pi events."""
from contextlib import redirect_stdout, redirect_stderr, nullcontext
import tempfile
from unittest.mock import Mock, patch
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"examples"/d) for d in ("gyro_d2","gyro_d1")]
import point
import point_view as view
from point_control import Sample, Shot, metrics
from point_view import CX, CY, K, pick, render
from adaptive import AdaptiveTracker
from gyro_d1_tracking_test import background, rotate_view, overlays


class Rig:
    """Artificial 60Hz video, fixed timing, synthetic held input. No USB/SSH."""
    def __init__(self,target=(30,-19),end=None,video=False):
        self.target, self.end = target, end or target
        self.shot = Shot(target)
        self.n = self.dropped = self.trim = 0
        self.loss_frames = set()
        self.deny = self.frozen = self.delayed = self.lost = self.bad_count = False
        self.limit = 1.20
        self.time = 10.
        self.first = 11.25
        self.calls = []
        self.gray = np.zeros((1080,1920),np.uint8)
        self.cache = {}
        self.video = video
        if video:
            self.bg = background(88)
        self.ui = SimpleNamespace(check=lambda:None)
        self.log = dict(version=1,target=target,command=list(self.shot.command),complete=False,rows=[])
        self.trim_time = None
        self.clock = lambda:self.time+.004

    def read(self, timeout):
        self.n += 1
        if self.n in self.loss_frames:
            self.dropped += 1
        self.time = 10+self.n/60
        t = round(self.time-self.first,9)
        self.step = min(6, max(0,round((t-.080)*60)))
        if self.video:
            if self.step not in self.cache:
                self.cache[self.step] = overlays(rotate_view(self.bg,90,*self.offset()),
                                                 moved=self.step>0)
            self.gray = self.cache[self.step]
        if not self.frozen or self.time < self.first+.2:
            self.gray[120,80] = self.n%255
        return self.time-.009, self.time, self.gray

    def trim_ready(self, received, now, *, dropped_at_start=0):
        return (self.dropped == dropped_at_start and
                (not self.delayed or self.time < self.first+.25))

    def offset(self):
        return tuple(-v*self.step/6 for v in self.end)

    def tracker(self, image):
        return SimpleNamespace(usable=True, check_px=None, measure=lambda gray:
                   (*self.offset(), .0 if self.lost and self.step>=4 else .94))

    def status(self):
        t = round(self.time-self.first,9)
        nx,_,ny,_ = self.shot.command
        state = 'idle' if t < 0 else 'active' if t < .08 else 'hold' if t < self.limit else 'release'
        return dict(id=int(t>=0),state=state,first=self.first if t>=0 else None,
                    stop=self.first+.08 if t>=.08 else None, x=nx-int(self.bad_count),y=ny,
                    trim=self.trim, trim_time=self.trim_time,age=.015,
                    startup=0,release=self.first+self.limit if t>=self.limit else None)

    def send(self, frame, i, nx,gz,ny,gy,trim):
        assert i==1 and (nx,gz,ny,gy)==self.shot.command and frame==self.time
        self.calls.append((frame,trim))
        if trim and not self.deny:
            self.trim=trim
            self.trim_time=frame+.016
        return True

    def run(self):
        return point.drive(self,self,self.shot,AdaptiveTracker if self.video else self.tracker,
                           self.ui,self.log,self.clock,lambda s:None)


class TestPoint(unittest.TestCase):
    def test_interrupted_diagonal_keeps_first_stop_and_never_scores(self):
        rig = Rig((32, -29))
        self.assertEqual(rig.shot.command, (6, -171, 6, -121))
        original = rig.status
        def status():
            s = original()
            if rig.time-rig.first >= .14:
                s.update(state="aborted", abort_seq=1317, abort_event="point_stop")
            return s
        rig.status = status
        with self.assertRaisesRegex(ValueError, "#1317 point_stop.*横6件 縦6件.*未判定"):
            rig.run()
        self.assertFalse(rig.log["complete"])
        self.assertEqual(rig.log["pi_abort"]["abort_seq"],1317)
        self.assertEqual(rig.log["rows"][-1][3], "HOLD")
        self.assertLess(rig.calls[-1][0],rig.time)
        with self.assertRaises(ValueError):
            point.replay(rig.log)

    def test_live_algorithm_on_synthetic_1080p_views(self):
        cv2.setNumThreads(2)
        for target in ((30,-19),(-30,16)):
            rig = Rig(target,video=True)
            lines = rig.run()
            self.assertIn('範囲内',lines[2])
            self.assertEqual(0,rig.trim)
            self.assertEqual(lines,point.replay(json.loads(json.dumps(rig.log))))
            score = rig.shot.score(rig.status())
            self.assertLess(score['error'],1.)
            self.assertLess(score['arrival_ms'],225)
            self.assertEqual('INSIDE',rig.ui.preview[1])
            self.assertTrue(all(s < rig.first+1.2 for s,_ in rig.calls))
            self.assertEqual(render(*rig.ui.preview).shape,(613,832,3))

    def test_change_between_click_and_start_blocks_output(self):
        rig=Rig(video=True)
        rig.ui.clicked=overlays(rotate_view(rig.bg,90,-11,0))
        with self.assertRaisesRegex(ValueError,"座標を選んだ"):
            rig.run()
        self.assertFalse(rig.calls)

    def test_one_trim_only_after_plateau(self):
        for sign in (1,-1):
            for residual in (-7,-3,0,3,7,14):
                rig=Rig((30*sign,-19),(30*sign-residual,-19))
                lines=rig.run()
                sent=[(t,v) for t,v in rig.calls if v]
                if abs(residual)==7:
                    self.assertEqual(len(sent),1)
                    self.assertGreaterEqual(sent[0][0]-rig.first,.28)
                    self.assertEqual(rig.trim,-60 if residual>0 else 60)
                    self.assertIn('範囲外',lines[2])
                else:
                    self.assertFalse(sent)
                self.assertEqual(lines,point.replay(rig.log))
        for end in ((0,0),(-30,-19),(24,0)):
            rig=Rig(end=end)
            rig.run()
            self.assertFalse(rig.trim)
        rig=Rig((0,18),(7,18))
        rig.run()
        self.assertFalse(rig.trim)

    def test_replay_and_missing_trim(self):
        rig=Rig(end=(23,-19))
        rig.deny=True
        self.assertIn("保留","".join(rig.run()))
        self.assertEqual('CHECK',rig.ui.preview[1])
        rig.log['target']=(0,9)
        with self.assertRaises(ValueError):
            point.replay(rig.log)

    def test_no_commands_after_fault(self):
        for key,value in dict(frozen=True,lost=True,delayed=True,bad_count=True,limit=.12,
                              loss_frames={88}).items():
            rig=Rig()
            setattr(rig,key,value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                rig.run()
            self.assertFalse(rig.log['complete'])
            self.assertFalse(rig.trim)
            self.assertTrue(all(t < rig.time for t,_ in rig.calls))

    def test_recover_after_picker_drops_on_vertical_click(self):
        rig=Rig((0,28),video=True)
        rig.ui.clicked=overlays(rig.bg.copy())
        rig.dropped=7
        rig.loss_frames={6,11}
        lines=rig.run()
        self.assertEqual(rig.shot.command,(0,0,6,134))
        self.assertEqual(rig.dropped,9)
        self.assertEqual(rig.log['capture']['drops_at_start'],7)
        self.assertEqual(rig.log['capture']['drops_before_tracking'],9)
        self.assertGreaterEqual(rig.shot.frames[0].received,10+36/60)
        self.assertIn('範囲内',lines[2])
        self.assertEqual(lines,point.replay(rig.log))

    def test_loss_after_warmup_never_rearms(self):
        for n in (26,49,74,84,120):
            rig=Rig((0,28))
            rig.dropped=3
            rig.loss_frames={n}
            with self.subTest(n=n),self.assertRaisesRegex(ValueError,'映像が欠落'):
                rig.run()
            self.assertEqual(rig.log['capture']['drops_total'],4)
            self.assertTrue(all(t < 10+n/60 for t,v in rig.calls))

    def test_resolution_change_is_distinct(self):
        rig=Rig()
        rig.gray=np.zeros((720,1280),np.uint8)
        with self.assertRaisesRegex(ValueError,"1280×720"):
            rig.run()
        self.assertEqual(rig.log['capture']['bad_shape'],[720,1280])
        self.assertFalse(rig.calls)

    def test_perpetual_drops_never_send(self):
        rig=Rig()
        rig.first=100
        rig.loss_frames=set(range(8,200,10))
        with self.assertRaisesRegex(ValueError,"25枚"):
            rig.run()
        self.assertFalse(rig.calls)

    def test_reject_bad_status_stale_and_conflicting_track(self):
        for f,s in [(Sample(1,1,0,0,1),dict(state="aborted",age=.02,id=1)),
                    (Sample(1,1,0,0,1),dict(state="idle",age=.3,id=0)),
                    (Sample(.96,1,0,0,1),dict(state="idle",age=0,id=0)),
                    (Sample(1,1,0,0,.9,3.5),dict(state="idle",age=0,id=0)),
                    (Sample(1,1,float('nan'),0,1),dict(state="idle",age=0,id=0))]:
            with self.assertRaises(ValueError):
                Shot((6,0)).update(f,s,1.001)

    def test_reject_brief_touch_oscillation_and_false_arrival(self):
        trace=[(i/60,30 if i%2 else (38 if i%4 else 22),0) for i in range(58)]
        result=metrics((30,0),trace)
        self.assertFalse(result['hit'])
        self.assertGreater(result['crossings'],10)
        self.assertEqual(result['overshoot'],8)
        self.assertIsNone(result['arrival_ms'])

    def test_cocoa_unknown_visibility_and_real_close(self):
        gray=np.zeros((1080,1920),np.uint8)
        with patch.object(view.sys,'platform','darwin'), patch.object(view,'cv2') as gui, patch.object(view,'render'), \
                patch.object(view,'_cocoa_visible',return_value=True) as native:
            gui.waitKey.return_value=-1
            gui.getWindowProperty.return_value=-1.
            gui.EVENT_LBUTTONDOWN=cv2.EVENT_LBUTTONDOWN
            for name in ('namedWindow','destroyAllWindows','setMouseCallback','imshow'):
                setattr(gui,name,Mock())
            with view.Window(True) as window:
                native.assert_called_once()
                window._mouse(cv2.EVENT_LBUTTONDOWN,CX+120,CY-76,0,None)
                self.assertIsNone(window.click)
                window.show((gray,'PICK'))
                window._mouse(cv2.EVENT_LBUTTONDOWN,CX+120,CY-76,0,None)
                self.assertEqual(window.click,(30,-19))
                native.return_value=False
                with self.assertRaises(RuntimeError):
                    window.show()
                gui.getWindowProperty.return_value=1.
                window.show()
                gui.getWindowProperty.return_value=0.
                with self.assertRaises(RuntimeError):
                    window.show()
                gui.waitKey.return_value=27
                with self.assertRaises(KeyboardInterrupt):
                    window.show()
            gui.destroyAllWindows.assert_called_once()

    def test_stages_recorded_before_click_without_commands(self):
        link=Mock()
        link.attach.return_value=dict(startup=0)
        link.status.return_value=dict(state="idle")
        camera=Mock()
        camera.read.side_effect=RuntimeError("end")
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path,"home",return_value=Path(tmp)), \
                redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError,"end"):
            with point.Startup() as startup:
                try:
                    point.run_trial(link,None,True,startup,lambda show:nullcontext(Mock()),
                                    lambda:nullcontext(camera),Mock())
                finally:
                    self.assertIn("クリック待ち",startup.path.read_text())
                    self.assertFalse((startup.folder/'point.json').exists())
                    link.send.assert_not_called()

    def test_pixel_and_click(self):
        self.assertEqual(pick(CX+K*30,CY-K*19),(30,-19))
        self.assertIsNone(pick(99,0))
        output=StringIO()
        with redirect_stdout(output):
            point.main(['--pixel','990','521'])
        self.assertIn('GZ -160×6  GY -157×3',output.getvalue())
        for options in (['--ssh','test@pi'],['--live'],['--pick'],['--pixel','1','1','--offset','0','0']):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                point.main(options)
        with self.assertRaises(ValueError):
            point.main(['--live','--ssh','test@pi','--offset','100','-30'])


if __name__ == '__main__':
    unittest.main()
