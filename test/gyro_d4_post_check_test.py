"""The optional second pass must not steer the original trajectory."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Row
import post_check
from gyro_d4_shelf_test import CENTER, scene


def trajectory():
    return [Row(i,i/60,CENTER,flow=(1.,0.),height=100) for i in range(13)]


def samples(rows,*,ambiguous=False,lost=False):
    for i,r in enumerate(rows):
        posts = [960+i,1170+i*2]
        if ambiguous:
            posts.append(745)
        if lost and i==5:
            posts.pop()
        yield r.pts,scene(*posts)


class PostCheckTest(unittest.TestCase):
    def test_fixed_order_and_separate_errors(self):
        rows = trajectory()
        original = rows.copy()
        pair = post_check.measure(samples(rows),rows)
        self.assertEqual(len(pair),13)
        self.assertLess(pair[0][0][0],pair[0][1][0])
        for speed in (1,2):
            wall = {k:(500+k*speed,400) for k in range(0,13,3)}
            result = list(post_check.scores(rows,pair,wall,6))
            self.assertEqual(len(result),3)
            for gap,local,near,other in result:
                np.testing.assert_allclose([gap,local,near,other],
                                          [6,6*(speed-1),6*(speed-1),6*(2-speed)],atol=.3)
        self.assertEqual(rows,original)

    def test_both_neighbors_rejected_and_loss_is_terminal(self):
        rows = trajectory()
        self.assertFalse(post_check.measure(samples(rows,ambiguous=True),rows))
        self.assertEqual(len(post_check.measure(samples(rows,lost=True),rows)),5)
        rows[3] = Row(3,rows[3].pts,None,stop="lost")
        self.assertEqual(len(post_check.measure(samples(rows),rows)),3)

    def test_common_grid_never_fills_a_gap_or_uses_mismatched_frames(self):
        rows = trajectory()
        pair = post_check.measure(samples(rows),rows)
        wall = {k:(400,400) for k in range(0,13,3)}
        wall[9] = None
        rows[2] = Row(2,rows[2].pts,CENTER)
        self.assertEqual(len(list(post_check.scores(rows,pair,wall,6))),1)
        with self.assertRaises(ValueError):
            post_check.measure(samples(rows[1:]),rows)


if __name__=="__main__":
    unittest.main()
