"""Exercise UI events and the worker without opening a device or a window."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from gyro_d4_scale_test import scene
import preview as p
from preview_track import Frame, Preview, View


def sample(i):
    return Frame(i,10+i/60,scene("front",160,960+3*i,540))


class EntryTest(unittest.TestCase):
    def test_live_only_by_explicit_opt_in(self):
        with patch.object(p,"live") as live, redirect_stderr(StringIO()):
            for argv in ([],["--liv"],["--live","--headless"],["--live","--ssh","host"],
                         ["--live","--snap"],["--replay","x.mp4","--window","0","0","12","0","200","--snap"],
                         ["--live","--click","1","2"],["--live","--replay","file.mp4"],
                         ["--live","--window","0","0","1","0","17"],["--replay","0"]):
                with self.subTest(argv=argv),self.assertRaises(SystemExit):
                    p.main(argv)
            live.assert_not_called()

    def test_no_implicit_camera_for_replay(self):
        with (patch.object(cv,"VideoCapture") as open_file, patch.object(p,"live") as live,
              redirect_stderr(StringIO())):
            for path in ("0","https://invalid.invalid/x.mp4","/dev/null"):
                self.assertEqual(p.main(["--replay",path,"--window","0","0","1","0","17",
                                         "--headless","--click","960","540"]),1)
            live.assert_not_called()
            open_file.assert_not_called()

    def test_replay_headless_draws_every_frame_and_checks_parallel_results(self):
        frames = [sample(i) for i in range(7)]
        tracker = Preview()
        expected = [tracker.feed(f,None if f.index else (0,(960,540))) for f in frames]
        stream = ((f.pts,f.image) for f in frames)
        with (patch.object(p,"recording",return_value=stream),patch.object(p,"live") as live,
              patch.object(p,"window") as window,patch.object(p,"draw",wraps=p.draw) as draw,
              redirect_stdout(StringIO())):
            self.assertEqual(p.main(["--replay","example.mp4","--window","0","0","6","10000","10100",
                                     "--click","960","540","--headless"]),0)
            live.assert_not_called()
            window.assert_not_called()
            self.assertEqual(draw.call_count,len(frames))
            for call,want in zip(draw.call_args_list,expected):
                actual = call.args[0]
                self.assertEqual((actual.center,actual.height,actual.prediction),
                                 (want.center,want.height,want.prediction))

    def test_closed_capture_and_display_on_timeout(self):
        capture = MagicMock()
        source = capture.LiveCapture.return_value.__enter__.return_value
        source.read_color.side_effect = RuntimeError("no video")
        with (patch.dict(sys.modules,{"capture":capture}),patch.object(sys,"path",sys.path.copy()),
              patch.object(p,"window") as window,redirect_stderr(StringIO()) as error,
              redirect_stdout(StringIO())):
            self.assertEqual(p.main(["--live"]),1)
            self.assertIn("no video",error.getvalue())
            capture.LiveCapture.assert_called_once_with(color=True)
            capture.LiveCapture.return_value.__exit__.assert_called_once()
            window.return_value.__exit__.assert_called_once()

    def test_snap_replay_uses_only_the_initial_image(self):
        stream = ((f.pts,f.image) for f in map(sample,range(3)))
        with (patch.object(p,"recording",return_value=stream),patch.object(p,"live") as live,
              patch.object(p,"window") as window,patch.object(p,"draw",wraps=p.draw) as draw,
              redirect_stdout(StringIO())):
            self.assertEqual(p.main(["--replay","example.mp4","--window","0","0","2","10000","10033",
                                     "--click","972","540","--snap","--headless"]),0)
            live.assert_not_called()
            window.assert_not_called()
            self.assertEqual(draw.call_args_list[0].args[0].center,(960,540))
            self.assertTrue(all(call.args[0].snapped for call in draw.call_args_list))


class EventTest(unittest.TestCase):
    def setUp(self):
        for name in ("imshow","waitKey","namedWindow","destroyWindow","setMouseCallback"):
            obj = patch.object(cv,name)
            obj.start()
            self.addCleanup(obj.stop)
        cv.waitKey.return_value = -1
        visibility = patch.object(p,"visible",return_value=True)
        self.visible = visibility.start()
        self.addCleanup(visibility.stop)
        self.ui = p.Window()

    def press(self,event=cv.EVENT_LBUTTONDOWN,x=640,y=424):
        self.ui.mouse(event,x,y,0,None)

    def test_click_bound_to_displayed_frame_and_reset_wins(self):
        self.ui.show(View(sample(0),"READY"))
        self.press()  # queued before the first event pump
        self.assertIsNone(self.ui.click)
        self.ui.poll()
        self.ui.show(View(sample(1),"READY"))
        self.press(y=20)
        self.assertIsNone(self.ui.click)
        self.press()
        self.press(x=123)
        self.assertEqual(self.ui.click,p.Click(1,(960,540),False))
        self.press(cv.EVENT_RBUTTONDOWN)
        self.assertIsNone(self.ui.click)
        self.assertTrue(self.ui.reset)

    def test_expired_frame_never_sent_to_display(self):
        f = sample(0)
        with patch.object(p,"monotonic",return_value=10.11):
            self.ui.show(View(Frame(0,f.pts,f.image,10.),"TRACKING",(960,540)))
        cv.imshow.assert_called_once()
        np.testing.assert_array_equal(cv.imshow.call_args.args[1],p.render(None,live=True,status="STALE"))
        self.assertTrue(self.ui.reset)

    def test_shift_click_and_cursor_shortcut_require_a_selectable_frame(self):
        for use_key in (False,True):
            ui = p.Window()
            cv.waitKey.return_value = ord("s") if use_key else -1
            ui.show(View(sample(0),"READY"))
            ui.mouse(cv.EVENT_MOUSEMOVE,648,424,0,None)
            ui.poll()
            self.assertIsNone(ui.click)
            if use_key:
                ui.poll()
            else:
                ui.mouse(cv.EVENT_LBUTTONDOWN,648,424,cv.EVENT_FLAG_SHIFTKEY,None)
            self.assertEqual(ui.click,p.Click(0,(972,540),True))
            ui.click = None
            ui.show(View(sample(1),"TRACKING",(960,540)))
            ui.mouse(cv.EVENT_LBUTTONDOWN,640,424,cv.EVENT_FLAG_SHIFTKEY,None)
            ui.poll()
            self.assertIsNone(ui.click)

    def test_reset_drops_pending_click_and_previous_result(self):
        live = p.Live()
        live.click = (0,(960,540))
        live.latest = View(sample(0),"TRACKING"),60.
        cv.waitKey.return_value = ord("r")
        self.ui.poll()
        self.assertIsNone(live.exchange(self.ui))
        self.assertIsNone(live.click)
        self.assertTrue(live.reset)

    def test_escape_and_close_release_window(self):
        for key in (27,ord("Q"),-1):
            cv.waitKey.return_value = key
            self.visible.return_value = key!=-1
            with self.assertRaises(p.Quit),p.window() as ui:
                ui.poll()
        self.assertEqual(cv.destroyWindow.call_count,3)

    def test_live_consumes_fifo_during_tracking_and_discards_inflight_result(self):
        live = p.Live()
        source = MagicMock(dropped=0)
        seen = []
        times = []
        tracker = Preview(clock=lambda: times[-1])
        def read(*,timeout,latest):
            i = len(times)
            if i:
                seen.append(live.exchange(self.ui)[0])
            if i==5:
                live.done.set()
            if i==1:
                live.click = (0,(960,540))
            frame = sample(i)
            times.append(frame.pts+.001)
            return frame.pts,times[-1],None,frame.image

        def feed(frame,click):
            if frame.index==5:
                self.ui.clear()
                live.exchange(self.ui)
            return original(frame,click)

        original = tracker.feed
        tracker.feed = feed
        source.read_color.side_effect = read
        with patch.object(p,"Preview",return_value=tracker),ThreadPoolExecutor(3) as workers:
            live.process(source,workers)
        self.assertEqual([c.kwargs["latest"] for c in source.read_color.call_args_list],
                         [True,True,False,False,False,False])
        self.assertIsNotNone(seen[-1].prediction)
        self.assertIsNone(live.latest)
        self.assertFalse(tracker.tracking)


if __name__=="__main__":
    unittest.main()
