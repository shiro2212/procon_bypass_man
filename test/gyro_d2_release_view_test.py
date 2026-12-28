"""Display-only D3 countdown. No camera, controller, SSH, or Cocoa window."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from gyro_d2_point_test import Rig, view
from point_control import LIFT


class Capture:
    """Collect preview metadata without retaining frames."""
    def __init__(self, rig, enabled):
        self.rig = rig
        self.events = []
        if enabled:
            self.verify = lambda *args: None

    def check(self):
        pass

    @property
    def preview(self):
        return self.last

    @preview.setter
    def preview(self, value):
        self.last = value
        self.events.append((self.rig.time,value[1],value[4:]))


class ReleaseViewTest(unittest.TestCase):
    def test_tenths_and_header_only_after_actual_release(self):
        gray = np.zeros((1080,1920),np.uint8)
        pos = (29.,-19.)
        previews = []
        for remaining, title in ((1.,'1.0'),(.251,'0.3'),(.1,'0.1'),(.001,'0.1'),(0.,'0.1')):
            with patch.object(cv2,'putText', wraps=cv2.putText) as labels:
                frame = view.render(gray,'HOLD',(30,-19),pos,remaining)
            words = [call.args[1] for call in labels.call_args_list]
            self.assertIn('HOLD    '+title+' s',words)
            self.assertNotIn('RELEASE',words)
            self.assertTrue(np.array_equal(frame[0,0],view.INK))
            previews.append(frame)
        counts = [np.all(f[view.TOP-1]==view.BLUE,axis=1).sum() for f in previews]
        self.assertEqual(counts,sorted(counts))
        self.assertEqual(counts[0],0)
        self.assertEqual(counts[-1],view.W*view.K)
        release = view.render(gray,'RELEASE',(30,-19),pos,0.)
        old = view.render(gray,'RELEASE',(30,-19),pos)
        self.assertTrue(np.array_equal(release[0,0],view.AMBER))
        self.assertTrue(np.array_equal(old[0,0],view.INK))
        self.assertTrue(np.array_equal(release[view.TOP:],old[view.TOP:]))
        self.assertFalse(gray.any())

    def test_controller_rows_and_cues_do_not_change(self):
        a,b = Rig(),Rig()
        a.ui,b.ui = Capture(a,False),Capture(b,True)
        self.assertEqual(a.run(),b.run())
        self.assertEqual(a.calls,b.calls)
        self.assertEqual(a.log,b.log)
        self.assertTrue(all(not args for _,_,args in a.ui.events))
        for t,label,args in b.ui.events:
            if label == 'HOLD':
                self.assertAlmostEqual(args[0],LIFT-(t-b.first))
            elif label == 'RELEASE':
                self.assertEqual(args,(0.,))
            else:
                self.assertFalse(args)
        release = next(t for t,label,_ in b.ui.events if label=='RELEASE')
        self.assertTrue(LIFT<=release-b.first<LIFT+1/60+.000001)


if __name__=="__main__":
    unittest.main()
