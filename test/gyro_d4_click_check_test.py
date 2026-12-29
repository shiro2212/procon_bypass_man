"""Synthetic observations only. No video, GUI or device access."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from click_check import main, Score, sweep
from preview_track import Click, View


def samples(count=13):
    return ((i/60,None) for i in range(count))


class ClickCheckTest(unittest.TestCase):
    def setUp(self):
        self.truth = {k:[960,540] for k in range(90,118,3)}
        self.clicks = []

        def track(frame,click):
            if click is not None:
                self.clicks.append(click)
            current = self.clicks[-1]
            center = (960,540) if current.snap else current.point
            return View(frame,"TRACKING",center)

        self.preview = Mock()
        self.preview.feed.side_effect = track
        guard = patch("click_check.Preview",return_value=self.preview)
        guard.start()
        self.addCleanup(guard.stop)

    def test_offsets_in_display_pixels_and_identical_input_pairs(self):
        exact,snap = sweep(samples(),90,self.truth)
        self.assertEqual(self.clicks,[Click(90,p,s) for p in
                         [(966,540),(954,540),(960,546),(960,534)] for s in (False,True)])
        self.assertEqual(exact,Score(4,4,4,16,16,0))
        self.assertEqual(snap,Score(4,4,4,16,16,16))
        self.assertEqual(self.preview.clear.call_count,8)

    def test_zero_offset_once_and_skip_unknown_starts_and_short_tail(self):
        self.truth[90] = None
        self.truth[108] = None
        exact,snap = sweep(samples(28),90,self.truth,offset=0)
        self.assertEqual(self.clicks,[Click(102,(960,540),s) for s in (False,True)])
        self.assertEqual(exact,Score(1,1,1,3,3,3,unknown=1,hidden=1))
        self.assertEqual(exact,snap)

    def test_rejected_and_lost_still_count_future_known_points(self):
        def loss(frame,click):
            center = None if (click and click.snap) or frame.index>=94 else (960,540)
            return View(frame,"TRACKING" if center else "LOST",center)

        self.preview.feed.side_effect = loss
        self.truth[93] = [975,540]
        self.truth[99] = None
        other = {93:[960,540],96:[970,540],102:[945,540]}
        exact,snap = sweep(samples(),90,self.truth,other,offset=0)
        self.assertEqual(exact,Score(1,1,0,3,1,0,2,1,1,0,1))
        self.assertEqual(snap,Score(1,0,0,3,0,0,2,0,1,0))
        self.assertEqual(self.preview.feed.call_count,6)

    def test_outside_video_counts_as_miss_without_clamping(self):
        self.truth[90] = [0,0]
        exact,snap = sweep(samples(),90,self.truth)
        for result in (exact,snap):
            self.assertEqual((result.trials,result.started,result.known),(4,2,16))
        self.assertEqual(len(self.clicks),4)

    def test_invalid_offset(self):
        for offset in (-1,21,1.5,True):
            with self.assertRaises(ValueError):
                sweep(samples(),90,self.truth,offset=offset)
        self.preview.feed.assert_not_called()

    def test_overlapping_rival_labels_are_not_distinct_comparisons(self):
        for score in sweep(samples(),90,self.truth,self.truth.copy()):
            self.assertEqual((score.compared,score.compared_outputs,score.wrong),(0,0,0))

    def test_cli_closes_recording_and_prints_only_counts(self):
        stream = samples()
        with (patch("click_check.recording",return_value=stream),
              patch("click_check.labels",return_value=self.truth),redirect_stdout(StringIO()) as out):
            main(["sample.mp4","--window","0","90","102","1500","1700",
                  "--truth","labels.json","--offset","0"])
        self.assertIsNone(stream.gi_frame)
        self.assertNotIn("sample.mp4",out.getvalue())
        self.assertEqual(out.getvalue().count("5px以内 4/4点"),2)


if __name__=="__main__":
    unittest.main()
