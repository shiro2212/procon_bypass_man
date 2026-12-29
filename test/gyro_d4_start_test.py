"""Starting on a new manual click is separate from continued tracking."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from follow import Row
from replay_score import Starts, start_sweep


def stub(samples,first,seed):
    # A fresh click is the only observation that may influence this fake track.
    for n,_ in enumerate(samples):
        yield Row(first+n,n/60,(seed.x+n,seed.y))


class StartTest(unittest.TestCase):
    def setUp(self):
        self.truth = {k:[100+k,300] for k in range(90,118,3)}

    @patch("replay_score.observe",side_effect=stub)
    def test_new_seed_only_at_interval_boundaries(self,observe):
        self.truth[96][0] += 6
        self.truth[99][0] -= 5
        self.truth[108] = None
        score = start_sweep(iter(range(28)),90,140,self.truth)
        self.assertEqual(score,Starts(2,2,2,7,7,6))
        self.assertEqual([c.args[2].x for c in observe.call_args_list],[190,202])

    def test_rejected_selection_leaves_four_misses(self):
        def reject(*args):
            raise ValueError("no target")
            yield
        with patch("replay_score.observe",side_effect=reject):
            self.assertEqual(start_sweep(range(13),90,140,self.truth),Starts(1,0,0,4))

    @patch("replay_score.observe",side_effect=stub)
    def test_hidden_start_skips_only_that_run(self,observe):
        self.truth[90] = None
        self.assertEqual(start_sweep(range(25),90,140,self.truth),Starts(1,1,1,4,4,4,1))

    def test_stop_is_in_denominator(self):
        def loss(*args):
            for n,row in enumerate(stub(*args)):
                yield row if n<5 else Row(row.frame,row.pts,None,stop="lost")
        with patch("replay_score.observe",side_effect=loss):
            self.assertEqual(start_sweep(range(13),90,140,self.truth),Starts(1,1,0,4,1,1))

    def test_bad_height_or_mid_track_failure_is_not_a_miss(self):
        def damaged(*args):
            yield Row(90,0,(190,300))
            raise ValueError("damaged")
        with self.assertRaises(ValueError):
            start_sweep(range(13),90,0,self.truth)
        with patch("replay_score.observe",side_effect=damaged),self.assertRaisesRegex(ValueError,"damaged"):
            start_sweep(range(13),90,140,self.truth)


if __name__=="__main__":
    unittest.main()
