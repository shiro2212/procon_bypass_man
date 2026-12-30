"""Drive the real D4 preview tracker with synthetic frames and a fake clock."""
from dataclasses import replace
from math import dist
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from gyro_d4_scale_test import scene
import outline
from preview_track import Click, Frame, Preview


def click(i):
    return 41+i,(960+4*i,540-2*i)


def sample(i,*,live=False):
    index,point = click(i)
    pts = 10+i/60
    return Frame(index,pts,scene("front",160,*point),pts+.005 if live else None)


class PreviewTrackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)

    def setUp(self):
        self.clock = Mock(return_value=10000.)
        self.preview = Preview(clock=self.clock)

    def assert_stopped(self,view,status):
        self.assertEqual(view.status,status)
        self.assertFalse(self.preview.tracking)
        self.assertIsNone(view.center)
        self.assertIsNone(view.height)
        self.assertIsNone(view.velocity)
        self.assertIsNone(view.prediction)
        self.assertFalse(view.snapped)
        self.assertFalse(view.caution)

    def test_purple_exact_and_snap_keep_original_pixels_and_predict(self):
        for snap in (False,True):
            tracker = Preview()
            for i in range(6):
                frame = sample(i)
                tile = frame.image[400:680,820:1100]
                tile[tile[:,:,1]==186] = (68,7,39)
                original = frame.image.copy()
                request = Click(41,(968 if snap else 960,540),snap)
                view = tracker.feed(frame,request if i==1 else None)
                self.assertIs(view.frame,frame)
                np.testing.assert_array_equal(frame.image,original)
                if i:
                    self.assertEqual(view.status,"TRACKING",view.reason)
                    self.assertEqual(view.snapped,snap)
                    self.assertLess(dist(view.center,click(i)[1]),2)
            self.assertLess(dist(view.prediction,(1000,522)),3)
            tracker.clear()
            self.assertEqual(tracker.feed(sample(6),click(6)).status,"TRACKING")

    def test_yellow_outline_has_priority_over_violet_stripes(self):
        frame = sample(0)
        tile = frame.image[400:680,820:1100]
        tile[tile[:,:,1]==22] = (68,7,39)
        with patch("preview_track.purple_target") as convert:
            view = self.preview.feed(frame,click(0))
            self.assertEqual(view.status,"TRACKING",view.reason)
            convert.assert_not_called()

    def test_purple_never_recolors_a_later_yellow_target_or_a_frozen_frame(self):
        first = sample(0)
        region = first.image[400:680,820:1100]
        region[region[:,:,1]==186] = (68,7,39)
        for duplicate in (False,True):
            self.preview = Preview()
            self.assertEqual(self.preview.feed(first,click(0)).status,"TRACKING")
            second = sample(1)
            if duplicate:
                second = replace(second,image=first.image.copy())
            self.assert_stopped(self.preview.feed(second),"FROZEN" if duplicate else "LOST")
            self.assertEqual(self.preview.feed(sample(2),click(2)).status,"TRACKING")

    def test_optional_centering_preserves_exact_click_and_measures_detached_feet(self):
        off = (972,540)
        frame = sample(0)
        self.assertEqual(Preview().feed(frame,(41,off)).center,off)
        for mode in ("front","side","split"):
            with self.subTest(mode=mode):
                image = scene(mode,160,960,540)
                view = Preview().feed(replace(frame,image=image),Click(41,off,True))
                self.assertEqual(view.center,(960,540))
                self.assertTrue(view.snapped)
                self.assertAlmostEqual(view.height,160,delta=2)

    def test_snap_never_picks_again_on_a_later_frame(self):
        first = sample(0)
        self.preview.feed(first)
        with patch("preview_track.snap_center",wraps=outline.snap_center) as snap:
            for i in range(1,6):
                view = self.preview.feed(sample(i),Click(41,(972,540),True))
                self.assertTrue(view.snapped)
                self.assertLess(dist(view.center,click(i)[1]),1)
            snap.assert_called_once()
            self.assertIs(snap.call_args.args[0],first.image)
        self.preview.clear()
        self.assertFalse(self.preview.feed(sample(6),click(6)).snapped)

    def test_unverified_snap_stops_without_direct_click_fallback(self):
        for point in ((940,540),(100,500)):
            self.assert_stopped(Preview().feed(sample(0),Click(41,point,True)),"REJECTED")
        with patch("preview_track.snap_center",side_effect=ValueError("ambiguous")):
            self.assert_stopped(self.preview.feed(sample(0),Click(41,(960,540),True)),"REJECTED")

    def test_snap_requires_the_same_unique_component_before_and_after(self):
        frame = sample(0)
        body = next(outline._components(frame.image,(960,540),None))
        other = ((964.,540.),*body[1:])
        for before,after in (([body,other],[body]),([body],[body,other]),([body],[other])):
            with patch("outline._components",side_effect=[before,after]):
                with self.assertRaises(ValueError):
                    outline.snap_center(frame.image,(968,540))

    def test_stripes_may_refine_only_a_frontal_and_consistent_body(self):
        def axis(offsets,head=958,body=954):
            image = np.full((1080,1920,3),(22,186,202),np.uint8)
            for i,dx in enumerate(offsets):
                cv.ellipse(image,(960+dx,500+i*22),(26,6),0,0,360,(26,22,30),-1)
            return outline._frontal_axis(image,head,body,540,200)
        self.assertEqual(axis([0,0,0,0]),960)
        self.assertEqual(axis([0,0,0]),956)
        self.assertEqual(axis([-6,-2,2,6]),956)
        self.assertEqual(axis([10,10,10,10]),956)
        self.assertEqual(axis([0,0,0,0],body=944),951)

    def test_warning_never_replaces_a_forecast_or_crosses_a_reset(self):
        self.preview.feed(sample(0),click(0))
        for i in range(1,4):
            self.preview.feed(sample(i))
        with patch.object(self.preview.forecast_check,"update",return_value=True):
            view = self.preview.feed(sample(4))
        self.assertTrue(view.caution)
        self.assertIsNotNone(view.prediction)
        self.assert_stopped(self.preview.feed(sample(6)),"GAP")
        self.assertFalse(self.preview.feed(sample(7),click(7)).caution)

    def test_click_starts_on_displayed_id_and_catches_up_to_latest_pixels(self):
        for i in range(6):
            frame = sample(i,live=True)
            self.clock.return_value = frame.received+.002
            view = self.preview.feed(frame,click(1) if i==4 else None)
            self.assertIs(view.frame,frame)
            if i<4:
                self.assert_stopped(view,"READY")
                continue
            self.assertEqual(view.status,"TRACKING")
            self.assertLess(dist(view.center,click(i)[1]),1)
            self.assertAlmostEqual(view.height,160,delta=2)
            if i==4:
                # Only four observations since the click, despite five inputs.
                self.assertIsNone(view.prediction)
        self.assertLess(dist(view.velocity,(240,-120)),2)
        self.assertLess(dist(view.prediction,(1000,522)),2)

    def test_expired_or_future_frame_id_never_defaults_to_latest(self):
        for index in (0,6):
            with self.subTest(index=index):
                self.preview = Preview(clock=self.clock)
                for i in range(5):
                    self.preview.feed(sample(i))
                self.assert_stopped(self.preview.feed(sample(5),click(index)),"STALE")

    def test_bad_click_rejected_even_if_current_frame_has_a_target(self):
        first = sample(0)
        first.image.fill(42)
        self.preview.feed(first)
        view = self.preview.feed(sample(1),click(0))
        self.assert_stopped(view,"REJECTED")
        self.assertTrue(view.reason)
        self.assertEqual(self.preview.feed(sample(2),click(2)).status,"TRACKING")

    def test_loss_during_catchup_cannot_relock_on_later_frame(self):
        self.preview.feed(sample(0))
        missing = sample(1)
        missing.image.fill(42)
        self.preview.feed(missing)
        last = sample(2)
        view = self.preview.feed(last,click(0))
        self.assertIs(view.frame,last)
        self.assert_stopped(view,"LOST")
        self.assertTrue(view.reason)
        self.assert_stopped(self.preview.feed(sample(3)),"LOST")

    def test_clicking_another_balloon_cannot_replace_active_target(self):
        other = scene("front",160,300,300)
        for i in range(5):
            frame = sample(i)
            frame.image[:,:500] = other[:,:500]
            view = self.preview.feed(frame,click(0) if i==0 else (frame.index,(300,300)))
            self.assertLess(dist(view.center,click(i)[1]),1)
        only_other = replace(sample(5),image=other)
        self.assert_stopped(self.preview.feed(only_other,(only_other.index,(300,300))),"LOST")
        self.assert_stopped(self.preview.feed(sample(6)),"LOST")

    def test_clear_resets_motion_and_prediction(self):
        first = self.preview.feed(sample(0),click(0))
        self.assertIsNone(first.velocity)
        for i in range(1,6):
            view = self.preview.feed(sample(i))
        self.assertIsNotNone(view.prediction)
        self.preview.clear()
        self.assert_stopped(self.preview.feed(sample(6)),"READY")
        fresh = self.preview.feed(sample(7),click(7))
        self.assertEqual(fresh.center,click(7)[1])
        self.assertIsNone(fresh.velocity)
        self.assertIsNone(fresh.prediction)

    def test_duplicate_pixels_stop_selection_and_tracking(self):
        first = sample(0)
        frozen = replace(sample(1),image=first.image.copy())
        for tracking in (False,True):
            with self.subTest(tracking=tracking):
                self.preview = Preview(clock=self.clock)
                self.preview.feed(first,click(0) if tracking else None)
                self.assert_stopped(self.preview.feed(frozen,click(0)),"FROZEN")
                self.assert_stopped(self.preview.feed(sample(2)),"LOST")

    def test_discontinuities_discard_track(self):
        second = sample(1)
        for change in (dict(index=43),dict(drops=1),dict(pts=10.008),
                       dict(pts=10.027),dict(pts=float("nan"))):
            with self.subTest(change=change):
                self.preview = Preview(clock=self.clock)
                self.preview.feed(sample(0),click(0))
                self.assert_stopped(self.preview.feed(replace(second,**change)),"GAP")

    def test_retained_click_can_expire_even_when_latest_frame_is_fresh(self):
        for i in range(5):
            frame = sample(i,live=True)
            self.clock.return_value = frame.received
            view = self.preview.feed(frame,click(0) if i==4 else None)
        self.assert_stopped(view,"STALE")

    def test_stale_arrival_queue_and_capture_timestamp(self):
        first = sample(0,live=True)
        for received,now in ((10.005,10.106),(10.005,10.004),(10.051,10.052),(9.999,10.)):
            with self.subTest(received=received,now=now):
                self.preview = Preview(clock=self.clock)
                self.clock.return_value = now
                frame = replace(first,received=received)
                self.assert_stopped(self.preview.feed(frame),"STALE")

    def test_tracking_result_that_expired_during_processing_is_hidden(self):
        first,second = sample(0,live=True),sample(1,live=True)
        self.clock.return_value = first.received
        self.assertEqual(self.preview.feed(first,click(0)).status,"TRACKING")
        self.clock.side_effect = [second.received,second.received+.101]
        self.assert_stopped(self.preview.feed(second),"STALE")

    def test_reject_non_bgr_or_non_1080p_frame(self):
        for shape,dtype in (((1080,1920),np.uint8),((720,1280,3),np.uint8),
                            ((1080,1920,3),np.float32)):
            with self.subTest(shape=shape,dtype=dtype),self.assertRaises(ValueError):
                self.preview.feed(Frame(1,0.,np.empty(shape,dtype)))


if __name__=="__main__":
    unittest.main()
