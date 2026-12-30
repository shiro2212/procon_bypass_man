"""Exercise both shelf kernels with upper wall edges, tied peaks and clipping."""
from pathlib import Path
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live
import appearance
import balloon_fast as fast_trial
from gyro_d5_balloon_track_test import BOX, PICK, POINT, sparse
from shelf import _candidates as original
from balloon_fast import _candidates as fast


class ShelfEquivalence(unittest.TestCase):
    def test_widths_borders_and_competing_peaks(self):
        rng = np.random.default_rng(2816)
        for h in (60,84.5,100,130):
            picture = rng.integers(74,126,(1080,1920,3),dtype=np.uint8)
            top = round(250+h*.5)
            picture[top:top+round(.22*h)] = 17
            for x in (40,95,130,620,810,970,1022,1250,1802,1860,1890):
                foot = top+round(.8*h)
                radius = round(.07*h)
                picture[top:foot,x-radius:x+radius+1] = 12
            for wide in (False,True):
                for x in (15,840.5,1917):
                    expected = list(original(picture,x,250,h,wide=wide))
                    self.assertTrue(expected)
                    self.assertEqual(expected,list(fast(picture,x,250,h,wide=wide)))
        # Asymmetric masking after equal peaks must also retain the scan order.
        picture.fill(100)
        picture[300:322] = 20
        for x in range(540,1410,55):
            picture[300:370,x-6:x+6] = 11
        expected = list(original(picture,960,250,100))
        self.assertGreater(len(expected),1)
        self.assertEqual(expected,list(fast(picture,960,250,100)))

    def test_blank_and_excluded(self):
        image = np.full((1080,1920,3),32,np.uint8)
        for y,h in ((180,85),(440,59),(700,131),(970,90)):
            for wide in (False,True):
                self.assertEqual([],list(fast(image,960,y,h,wide=wide)))



class ClickEquivalence(unittest.TestCase):
    def setUp(self):
        self.now = .010
        self.practice = Mock(lobby=lambda image: True)
        self.practice.yellow = live.Practice.yellow
        self.detector = Mock(return_value=[BOX])
        self.bg = np.random.default_rng(73).integers(0,55,(1080,1920,3),dtype=np.uint8)
        self.pool = ThreadPoolExecutor(4)
        self.addCleanup(self.pool.shutdown)

    def frame(self,i):
        image = sparse(self.bg,POINT[0]+2*i,POINT[1])
        self.now = i/60+.010
        return live.Frame(i,i/60,image,i/60+.005)

    def trial(self):
        trial = fast_trial.create_trial(self.practice,self.pool,self.detector,clock=lambda:self.now)
        self.addCleanup(trial.reset)
        return trial

    def test_identical_crop_only_in_scope(self):
        im = self.frame(0).image
        active = fast_trial._Click(im)
        with patch.object(appearance,"_labels",wraps=appearance._labels) as counts:
            token = appearance.click_work.set(active)
            try:
                body, = appearance._components(im,POINT,None)
                self.assertEqual(counts.call_count,1)
                same, = appearance._components(im,POINT,None,coarse=True,torso=True)
                self.assertTrue(np.shares_memory(body[2],same[2]))
                self.assertEqual(counts.call_count,1)
                list(appearance._components(im,(POINT[0]+1,POINT[1]),None))
                list(appearance._components(im,POINT,body[1]))
                list(appearance._components(im.copy(),POINT,None))
                self.assertEqual(counts.call_count,4)
                self.assertIsNone(self.pool.submit(appearance.click_work.get).result())
            finally:
                appearance.click_work.reset(token)
            list(appearance._components(im,POINT,None))
            self.assertEqual(counts.call_count,5)

    def test_delayed_selection_and_no_extra_inference(self):
        run = self.trial()
        first = self.frame(0)
        self.assertEqual(run.step(first).status,"READY")
        self.assertEqual(run.step(self.frame(1),PICK).status,"CHECK")
        self.assertIsNone(appearance.click_work.get())
        self.assertIs(self.detector.call_args.args[0],first.image)
        self.assertEqual(run.clicked_at,first.received)
        for i in range(2,12):
            run.step(self.frame(i))
        self.detector.assert_called_once()
        self.assertTrue(any(run.link.decisions))

    def test_no_grant_after_late_detector_or_exception(self):
        def slow(*args):
            self.now += .031
            return [BOX]
        run = self.trial()
        self.detector.side_effect = slow
        self.assertEqual(run.step(self.frame(0),PICK).reason,"STALE")
        self.assertFalse(run.link.decisions)
        self.assertIsNone(appearance.click_work.get())
        self.detector.side_effect = RuntimeError("detector stopped")
        with self.assertRaisesRegex(RuntimeError,"detector stopped"):
            run.step(self.frame(0),PICK)
        self.assertIsNone(appearance.click_work.get())
        self.assertFalse(run.link.decisions)

    def test_reference_failure_still_rejects(self):
        run = self.trial()
        # Hold the read-only verification until the separate self-check
        # starts. Its negative result must prevail over a matching image.
        worker_started = Event()
        main_started = Event()
        caller = get_ident()
        locate = appearance.Reference.locate
        def check(ref,*args,**kwargs):
            if get_ident()!=caller:
                worker_started.set()
                self.assertTrue(main_started.wait(3.))
                return None
            main_started.set()
            return locate(ref,*args,**kwargs)
        with patch.object(appearance.Reference,"locate",check):
            view = run.step(self.frame(0),PICK)
        self.assertTrue(worker_started.is_set())
        self.assertEqual(view.reason,"REJECTED")
        self.assertFalse(run.link.decisions)
        self.assertIsNone(appearance.click_work.get())


if __name__=="__main__":
    unittest.main()
