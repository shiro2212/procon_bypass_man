"""No device imports. Verify visual gating and a closed loop with delayed response."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live
from control import Trial, horizontal, Motion
from preview_track import Frame, View
from gyro_d4_scale_test import scene


def tracked(i,x,flow=(0,0),forecast=None):
    t = 5+i/60
    return View(Frame(i,t,None,t+.005),"TRACKING",(x,540),100,
                prediction=(x if forecast is None else forecast,540),flow=flow)


class FeedbackTests(unittest.TestCase):
    def test_zero_on_caution_or_reversal_never_reverse_on_prediction_alone(self):
        self.assertEqual(horizontal(tracked(0,900)),60)
        self.assertEqual(horizontal(tracked(0,1000)),-40)
        self.assertEqual(horizontal(tracked(0,1000,forecast=959)),0)
        self.assertEqual(horizontal(tracked(0,960,forecast=1060)),0)
        self.assertEqual(horizontal(tracked(0,964,forecast=1800)),0)
        self.assertEqual(horizontal(tracked(0,949,forecast=958)),0)
        self.assertEqual(horizontal(replace(tracked(0,911),caution=True)),0)

    def test_boost_needs_both_offsets_and_no_warning(self):
        for sign in (1,-1):
            for offset,lead,expected in ((48,48,60),(47,100,40),(100,47,40),
                                         (120,80,60),(24,24,40),(23,90,20),(50,23,20),
                                         (30,0,0),(40,-60,0),(5,30,0)):
                view = tracked(0,960+offset*sign,forecast=960+lead*sign)
                self.assertEqual(horizontal(view),-expected*sign)
                self.assertEqual(horizontal(replace(view,caution=True)),0)
        for x in (float("nan"),float("inf")):
            self.assertEqual(horizontal(tracked(0,x,forecast=1050)),0)
            self.assertEqual(horizontal(tracked(0,1050,forecast=x)),0)

    def test_large_error_steps_down_before_crossing(self):
        for sign in (1,-1):
            pending = [0]*6
            x = 960+100*sign
            for i in range(120):
                x += pending.pop(0)
                predicted = x+sum(pending)
                cmd = horizontal(tracked(i,x,forecast=predicted))
                pending.append(cmd/60*1.87)
                self.assertGreaterEqual((x-960)*sign,0)
            self.assertLess(abs(x-960),10)

    def test_delayed_simulated_response_both_directions(self):
        for sign in (-1,1):
            pending = [0]*6
            x = 960+20*sign
            moves = []
            for i in range(110):
                x += sign*.25+pending.pop(0)
                cmd = horizontal(tracked(i,x,forecast=x+sign*1.5))
                moves.append(cmd)
                pending.append(cmd/20*.72)
            self.assertEqual(set(moves),{0,-20*sign})
            self.assertLess(abs(x-960),12)

    def test_slow_stepped_motion_but_not_oscillation(self):
        a,b = Motion(),Motion()
        for i in range(13):
            a.update(tracked(i,960+i//2))
            b.update(tracked(i,960+i%2))
        self.assertIsNotNone(a.moving)
        self.assertIsNone(b.moving)

    def test_motion_requires_background_relative_evidence(self):
        for flow in (None,(2,0),(12,1)):
            m = Motion()
            self.assertFalse(any(m.update(tracked(i,960+2*i,flow)) for i in range(30)))
        m = Motion()
        for i in range(6):
            self.assertEqual(m.update(tracked(i,960+2*i)),i==5)
        for i in range(6,30):
            moved = m.update(tracked(i,970))
        self.assertFalse(moved)


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.practice,self.link = Mock(),Mock()
        self.practice.lobby.return_value = self.practice.yellow.return_value = True
        self.link.grant.return_value = "wait"
        self.trial = Trial(self.practice,self.link,clock=lambda: self.clock)

    def step(self,i,*,healthy=True,late=False,static=False):
        view = tracked(i,990 if static else 990+i)
        self.clock = view.frame.received+(.040 if late else .008)
        with patch.object(self.trial.preview,"feed",return_value=view):
            click = live.Click(0,(990,540),True) if i==0 else None
            return self.trial.step(view.frame,click,healthy=lambda:healthy)

    def test_only_fresh_verified_motion_can_request_a_lease(self):
        for i in range(5):
            self.assertEqual(self.step(i).status,"CHECK")
        self.link.grant.assert_not_called()
        self.assertEqual(self.step(5).status,"ARMING")
        self.assertEqual(self.link.grant.call_args.kwargs["clicked_at"],tracked(0,990).frame.received)
        self.assertEqual(self.link.grant.call_args.args[2],-40)
        self.link.grant.return_value = "hold"
        self.assertEqual(self.step(6).status,"HELD")
        self.link.grant.return_value = "stop"
        self.link.stop_reason = "RELEASE"
        stopped = self.step(7)
        self.assertEqual((stopped.status,stopped.reason),("STOP","RELEASE"))
        self.assertFalse(self.trial.preview.tracking)

    def feed(self,i,x,flow=(0,0),age=.008):
        view = tracked(i,x,flow=flow)
        self.clock = view.frame.received+age
        with patch.object(self.trial.preview,"feed",return_value=view):
            return self.trial.step(view.frame,live.Click(i,(x,540),True) if not i else None)

    def test_wider_radius_only_after_hold_and_never_after_reset(self):
        self.assertEqual(self.feed(0,1281).reason,"TARGET")
        for i in range(7):
            self.feed(i,1274+i)
        self.assertEqual(self.feed(7,1281).reason,"TARGET")  # still ARMING
        self.link.grant.return_value = "hold"
        for i in range(7):
            self.feed(i,1274+i)
        for i in range(7,167):
            self.assertEqual(self.feed(i,1274+i).status,"HELD")
        self.assertEqual(self.feed(167,1441).reason,"TARGET")
        self.assertEqual(self.feed(0,1281).reason,"TARGET")

    def test_pan_verification_never_moves_and_is_bounded(self):
        self.link.grant.return_value = "hold"
        for i in range(7):
            self.feed(i,900+i)
        seen = 0
        for i in range(7,45):
            v = self.feed(i,906+6*(i-6),(5,0))
            if v.status=="VERIFY":
                seen += 1
                self.assertEqual(self.link.grant.call_args.args[2],0)
            elif v.status=="STOP":
                self.assertEqual(v.reason,"MOTION")
                break
        self.assertTrue(0<seen<=13)
        self.assertLess(i,37)
        self.assertFalse(self.trial.held)

    def test_no_verification_on_missing_flow_reversal_loss_or_stale_frame(self):
        for mode in ("missing","reverse","target","stale","release"):
            self.setUp()
            self.link.grant.return_value = "hold"
            for i in range(7):
                self.feed(i,900+i)
            for i in range(7,25):
                v = self.feed(i,906+6*(i-6),(5,0))
            self.assertEqual(v.status,"VERIFY")
            if mode=="target":
                self.practice.yellow.return_value = False
            if mode=="release":
                self.link.grant.return_value = "stop"
                self.link.stop_reason = "RELEASE"
            self.link.grant.reset_mock()
            v = self.feed(25,1020 if mode!="reverse" else 1018,
                          None if mode=="missing" else (5,0),.035001 if mode=="stale" else .008)
            self.assertEqual(v.status,"STOP",mode)
            if mode!="release":
                self.link.grant.assert_not_called()
            else:
                self.assertEqual(self.link.grant.call_args.args[2],0)

    def test_three_seconds_is_also_a_mac_limit(self):
        self.link.grant.return_value = "hold"
        for i in range(185):
            v = self.feed(i,850+i)
        self.assertEqual(v.status,"HELD")
        self.link.grant.reset_mock()
        self.assertEqual(self.feed(185,1035).reason,"LIMIT")
        self.link.grant.assert_not_called()

    def test_label_or_shape_lost_stale_video_or_gui_never_renews(self):
        for failure in ("lobby","yellow","stale","gui"):
            self.setUp()
            for i in range(6):
                self.step(i)
            self.link.grant.reset_mock()
            if failure in ("lobby","yellow"):
                getattr(self.practice,failure).return_value = False
            self.assertEqual(self.step(6,late=failure=="stale",healthy=failure!="gui").status,"STOP")
            self.link.grant.assert_not_called()

    def test_static_target_never_arms(self):
        for i in range(95):
            self.step(i,static=True)
        self.link.grant.assert_not_called()

    def test_stop_clears_history_across_pause_and_requires_new_click(self):
        cv.setNumThreads(2)
        self.clock = 5.01
        frame = Frame(1,5,scene("front",160,960,540),5.005)
        self.assertEqual(self.trial.step(frame,(1,(960,540),True)).status,"CHECK")
        self.trial.stop(frame,"CLEAR")
        self.clock = 5.71
        new = replace(frame,index=43,pts=5.7,received=5.705)
        self.assertEqual(self.trial.step(new).status,"READY")
        self.link.grant.assert_not_called()

    def test_never_selects_a_purple_balloon(self):
        self.clock = 5.01
        image = scene("front",160,960,540)
        image[image[:,:,1]==186] = (68,7,39)
        frame = Frame(1,5,image,5.005)
        self.assertEqual(self.trial.step(frame,(1,(960,540),True)).reason,"REJECTED")
        self.link.grant.assert_not_called()

    def test_press_prompt_and_rejection_never_authorize_movement(self):
        self.assertTrue(live.ready_hint("READY").startswith("SHIFT + CLICK"))
        self.assertTrue(live.ready_hint("RELEASE").startswith("Release RIGHT"))
        for hint in (None,"WAIT"):
            self.assertTrue(live.ready_hint(hint).startswith("Hold RIGHT"))
        self.clock = 5.01
        f = Frame(0,5,scene("front",160,960,540),5.005)
        result = self.trial.step(f,live.Click(0,(760,540),True))
        self.assertEqual(result.reason,"REJECTED")
        self.assertTrue(self.trial.rejection)
        self.link.idle.assert_not_called()
        self.link.grant.assert_not_called()

    def test_video_worker_survives_delayed_first_hint(self):
        wire = live.FollowLink("test@offline")
        wire.link.process = Mock()
        wire.link.process.poll.return_value = None
        wire.probe = wire.bound = (1000000000,)*4
        app,source = live.Live(),Mock(dropped=0)
        seen,writes = [],[]
        image = np.zeros((1080,1920,3),np.uint8)
        def read(**kwargs):
            if app.latest is not None:
                view,fps,hold = app.latest
                seen.append((view.frame.index,view.status,hold))
            i = len(seen)
            now = app.last_ui = 1.01+i*.018
            clock.return_value = now
            wire.link.process.stdout.read.return_value = {
                8:b'["HINT",1,"READY"]\n',9:b'["HINT",2,"WAIT"]\n'}.get(i)
            if i==10:
                app.done.set()
            frame = image.copy()
            frame[0,0] = i
            return now-.009,now,None,frame
        source.read_color.side_effect = read
        with patch("link.time.monotonic") as clock,patch("live.monotonic",clock), \
                patch("live.Trial",side_effect=lambda p,w,m:Trial(p,w,m,clock=clock)), \
                patch("link.os.write",side_effect=lambda fd,msg:writes.append(msg) or len(msg)), \
                patch("builtins.print"):
            app.worker(source,Mock(),wire,Mock(),Mock())
        self.assertEqual([(i,status) for i,status,_ in seen],[(i,"READY") for i in range(10)])
        self.assertEqual([hold for _,_,hold in seen[6:]],["SYNC","SYNC","SYNC","WAIT"])
        self.assertEqual(writes,[b"HINT 1\n",b"HINT 2\n"])

    def test_waiting_for_pi_displays_video_but_never_selects(self):
        ui = live.Screen()
        ui.selectable = ui.arm = 1
        frame = replace(tracked(2,960).frame,image=np.zeros((1080,1920,3),np.uint8),received=None)
        with patch.object(cv,"imshow") as show:
            ui.show(View(frame,"READY"),60,"SYNC")
            show.assert_called_once()
        self.assertIsNone(ui.arm)
        self.assertIsNone(ui.selectable)
        ui.mouse(cv.EVENT_LBUTTONDOWN,640,424,cv.EVENT_FLAG_SHIFTKEY,None)
        self.assertIsNone(ui.click)

    def test_click_on_displayed_frame_never_leaks_into_new_selection(self):
        ui = live.Screen()
        frame = replace(tracked(0,960).frame,image=np.zeros((1080,1920,3),np.uint8),received=None)
        with patch.object(cv,"imshow"),patch("live.preview.visible",return_value=True),patch.object(cv,"waitKey",return_value=-1):
            ui.show(View(frame,"READY"),60)
            ui.poll()
            ui.mouse(cv.EVENT_LBUTTONDOWN,640,424,0,None)
            self.assertIsNone(ui.click)
            with patch.object(cv,"waitKey",return_value=ord("s")):
                ui.poll()
            self.assertIsNone(ui.click)
            ui.mouse(cv.EVENT_LBUTTONDOWN,640,424,cv.EVENT_FLAG_SHIFTKEY,None)
            self.assertEqual(ui.click,live.Click(0,(960,540),True))
            ui.clear()
            ui.show(replace(tracked(0,960),frame=frame,status="HELD"),60)
            ui.mouse(cv.EVENT_LBUTTONDOWN,640,424,cv.EVENT_FLAG_SHIFTKEY,None)
            self.assertIsNone(ui.click)

    def test_plain_click_and_reselection_do_not_arm(self):
        frame = Frame(1,5,scene("front",160,960,540),5.005)
        self.clock = 5.01
        self.assertEqual(self.trial.step(frame,live.Click(1,(960,540))).reason,"SELECT")
        request = live.Click(1,(960,540),True)
        self.assertEqual(self.trial.step(frame,request).status,"CHECK")
        self.assertEqual(self.trial.step(frame,request).reason,"SELECT")
        self.assertIsNone(self.trial.clicked_at)
        self.link.grant.assert_not_called()

    def test_delayed_click_is_bound_to_displayed_frame_not_processing_time(self):
        from gyro_d4_preview_track_test import sample, click
        first,point = click(0)
        frames = [sample(i,live=True) for i in range(4)]
        for f in frames:
            self.clock = f.received+.004
            v = self.trial.step(f,live.Click(first,point,True) if f is frames[-1] else None)
        self.assertEqual(v.status,"CHECK")
        self.assertEqual(self.trial.clicked_at,frames[0].received)
        self.assertLess(self.trial.clicked_at,frames[-1].received)
        self.trial.reset()
        self.assertIsNone(self.trial.clicked_at)


if __name__=="__main__":
    unittest.main()
