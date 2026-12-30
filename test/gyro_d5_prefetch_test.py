"""Compare prepared D4 observations and fresh clicks on the same source frames."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import Mock, patch

import cv2 as cv

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live
import prefetch
from gyro_d4_preview_track_test import sample, click


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        cv.setNumThreads(2)
        self.pool = ThreadPoolExecutor(3)
        self.workers = ThreadPoolExecutor(2)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.workers.shutdown)
        self.cache = prefetch.Prefetch(self.workers,self.pool)
        self.addCleanup(self.cache.clear)
        self.frames = [sample(i,live=True) for i in range(7)]
        self.start,self.point = click(0)

    def test_reuse_replays_each_observation_and_continues_same_history(self):
        old = live.preview.Preview(clock=lambda:self.now,match_pool=self.pool)
        new = live.preview.Preview(clock=lambda:self.now,match_pool=self.pool)
        new.prefetch = self.cache
        for i,f in enumerate(self.frames):
            self.now = f.received+.004
            request = live.Click(self.start,self.point,True) if i==3 else None
            expected = old.feed(f,request)
            with patch("preview_track.observe",side_effect=AssertionError("unexpected restart")):
                actual = new.feed(f,request)
            self.assertEqual(replace(actual,cost_ms=None),replace(expected,cost_ms=None))
            if i<3:
                self.cache.ready(f,self.point)
                self.assertTrue(self.cache.entries[0].job.result(timeout=3))
        self.assertIsNotNone(actual.prediction)
        self.assertFalse(self.cache.entries)
        old.clear()
        new.clear()

    def test_shift_with_offset_reuses_only_the_exact_snapped_center(self):
        a,b = self.frames[:2]
        hover = (self.point[0]+4,self.point[1]-2)
        self.cache.ready(a,hover)
        entry = self.cache.entries[0]
        self.assertTrue(entry.job.result(timeout=3))
        self.assertNotEqual(entry.point,hover)
        self.assertEqual(entry.point,self.point)
        self.assertIsNotNone(self.cache.take([a,b],entry.point,iter(())))

    def test_refuse_changed_point_frame_history_reset_and_wrong_executor(self):
        a,b,c = self.frames[:3]
        with self.assertRaises(ValueError):
            prefetch.Prefetch(self.pool,self.pool)
        for first,second,point in ((replace(a),b,self.point),
                                   (a,replace(b),self.point),(a,b,(959,540))):
            self.cache.ready(a,self.point)
            self.cache.ready(b,self.point)
            self.assertIsNone(self.cache.take([first,second,c],point,iter(())))
        self.cache.ready(a,self.point)
        self.cache.clear()
        self.assertIsNone(self.cache.take([a,b],self.point,iter(())))

    def test_busy_workers_skip_precomputation_without_delaying_forever(self):
        entered = Event()
        resume = Event()
        def delay(self):
            entered.set()
            resume.wait(3)
            return False
        with patch.object(prefetch._Candidate,"compute",delay):
            try:
                a,b = self.frames[:2]
                self.cache.ready(a,self.point)
                self.assertTrue(entered.wait(1))
                self.assertIsNone(self.cache.take([a,b],self.point,iter(())))
                self.assertFalse(resume.is_set())
                for i in range(30):
                    self.cache.ready(replace(a,index=i),self.point)
                    self.cache.clear()
                self.assertLessEqual(len(self.cache.pending),prefetch.MAX_JOBS)
            finally:
                resume.set()

    def test_hover_cannot_arm_or_make_an_expired_click_valid(self):
        link = Mock()
        trial = live.Trial(Mock(),link,self.pool,clock=lambda:self.now)
        trial.preview.prefetch = self.cache
        for f in self.frames[:3]:
            self.now = f.received+.003
            self.assertEqual(trial.step(f).status,"READY")
            self.cache.ready(f,self.point)
        self.now = self.frames[0].received+.066
        stopped = trial.step(self.frames[3],live.Click(self.start,self.point,True))
        self.assertEqual((stopped.status,stopped.reason),("STOP","STALE"))
        link.grant.assert_not_called()
        self.assertFalse(self.cache.entries)

    def test_original_time_boundary_when_motion_confirmed(self):
        for age,expected in ((.034999,"ARMING"),(.035001,"STOP")):
            link = Mock()
            link.grant.return_value = "wait"
            trial = live.Trial(Mock(),link,self.pool,clock=lambda:f.received+age)
            trial.preview.prefetch = self.cache
            for i,f in enumerate(self.frames):
                v = live.View(f,"TRACKING",(970+i,540),90,prediction=(980+i,540),flow=(0,0))
                with patch.object(trial.preview,"feed",return_value=v):
                    result = trial.step(f,live.Click(f.index,self.point,True) if i==0 else None)
                if i==5:
                    break
            self.assertEqual(result.status,expected)
            if expected=="STOP":
                self.assertEqual(result.reason,"STALE")
                link.grant.assert_not_called()
            else:
                link.grant.assert_called_once()


if __name__=="__main__":
    unittest.main()
