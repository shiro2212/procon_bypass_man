"""Offline checks of the repeated point picker. No real camera or window."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples' / 'gyro_d2'))
import point_view as view
from point_view import CX, CY, K, TOP, W, H


def result(verdict):
    return dict(round=1, verdict=verdict, target=(32, -29),
                error=2.45, arrival_ms=233.31, x=30., y=-27.)


class RepeatViewTest(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((1080, 1920), 145, np.uint8)

    def test_mask_matches_plan_including_zero_axes_and_asymmetric_pitch(self):
        mask, _ = view._zones()
        self.assertEqual(mask.shape, (H*K, W*K))
        for dx in range(-W//2+1, W//2):
            for dy in range(-H//2+1, H//2):
                p = view.pick(CX+K*dx, CY+K*dy)
                self.assertEqual(bool(mask[CY-TOP+K*dy, CX+K*dx]), view._valid(p), p)
        for dx, dy in ((0,-38),(0,33),(6,0),(60,-38),(-60,33),(0,0)):
            for i in range(-3,4):
                for j in range(-3,4):
                    x, y = CX+K*dx+i, CY+K*dy+j
                    self.assertEqual(bool(mask[y-TOP,x]), view._valid(view.pick(x,y)))

    def test_idle_click_motion_and_key_events(self):
        w = view.Window(True)

        def click(x, y):
            w._mouse(cv2.EVENT_LBUTTONDOWN, CX+K*x, CY+K*y, 0, None)

        with patch.object(cv2,'imshow'), patch.object(view,'_visible',return_value=True), \
                patch.object(cv2,'waitKey',return_value=-1) as key:
            w.show((self.gray, 'PICK'))
            w._mouse(cv2.EVENT_MOUSEMOVE,CX+K*32,CY-K*29,0,None)
            self.assertEqual(w.hover,(32,-29))
            self.assertIsNone(w.click)
            for x, y in ((-61,0),(0,0),(1,-29),(20,-7),(0,34),(0,-39)):
                click(x,y)
                self.assertIsNone(w.click)
            click(32,-29)
            click(0,28)
            self.assertEqual(w.click,(32,-29))
            w.click = None
            click(-30,0)
            self.assertIsNone(w.click)
            for state in ('WAIT','PRESS','HOLD','RELEASE','ABORT'):
                w.show((self.gray,state))
                click(0,28)
                self.assertIsNone(w.click)
            w.round_no = 2
            w.result = result('ABORT')
            def queued(_):
                click(0,28)
                return -1
            key.side_effect = queued
            w.show((self.gray,'PICK'))
            self.assertIsNone(w.click)
            key.side_effect = None
            click(60,0)
            self.assertEqual(w.click,(60,0))
            for value in (27,ord('q'),ord('Q')):
                key.return_value = value
                with self.assertRaises(KeyboardInterrupt):
                    w.show()
            key.return_value = -1
            with patch.object(view,'_visible',return_value=False), self.assertRaises(RuntimeError):
                w.show()

    def test_preview_only_and_last_result(self):
        for verdict in ('INSIDE','OUTSIDE','CHECK','ABORT'):
            record = result(verdict)
            if verdict == 'ABORT':
                record.update(error=None, arrival_ms=None)
            with patch.object(cv2, 'putText', wraps=cv2.putText) as draw:
                for label, n, hover in (('PICK',2,(32,-29)),('PICK',2,(0,0)),(verdict,1,None)):
                    draw.reset_mock()
                    image = view.render(self.gray,label,round_no=n,result=record,hover=hover)
                    self.assertEqual(image.shape,(613,832,3))
                    self.assertTrue(np.all(self.gray == 145))
                    labels = [call.args[1] for call in draw.call_args_list]
                    if hover is not None:
                        self.assertIn('LAST  01',labels)
                        self.assertIn('OUT OF RANGE' if hover == (0,0) else 'CLICK   X+32   Y-29',labels)
                    if verdict == 'ABORT':
                        self.assertIn('NO SCORE',labels)
                        self.assertFalse(any(s.startswith('GAP') for s in labels))
                    else:
                        self.assertIn('REACH  233 ms',labels)
                        self.assertTrue(any(s.startswith('GAP') for s in labels))


if __name__ == '__main__':
    unittest.main()
