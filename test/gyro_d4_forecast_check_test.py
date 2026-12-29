"""Synthetic PTS and centers only. No capture, recording or display."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from forecast_check import ForecastCheck


class ForecastCheckTest(unittest.TestCase):
    def setUp(self):
        self.check = ForecastCheck()

    def test_constant_velocity_with_uneven_intervals(self):
        for t in (0.,.010,.020,.045,.070,.085,.100,.120,.145,.170):
            point = (100+800*t,200-300*t)
            self.assertFalse(self.check.update(t,point,(point[0]+80,point[1]-30)))

    def test_first_prediction_uses_previous_centers_and_both_axes(self):
        for i in range(4):
            self.assertFalse(self.check.update(i*.020,(100,200),None))
        # 6 px in each axis over 40 ms. 15 px on each axis over 100 ms,
        # but the vector change exceeds 20 px.
        self.assertTrue(self.check.update(.080,(106,206),(106,206)))

    def test_miss_uses_time_instead_of_frame_number(self):
        for step,intervals in ((.020,5),(.010,10),(1/60,6)):
            with self.subTest(step=step):
                self.check.clear()
                self.assertFalse(self.check.update(0.,(100,200),(121,200)))
                for i in range(1,intervals+2):
                    self.assertEqual(self.check.update(i*step,(100,200),(100,200)),
                                     i==intervals)

    def test_only_matching_old_prediction_can_warn(self):
        for elapsed,error,expected in ((.096,30,False),(.098,21,True),
                                       (.100,20,False),(.102,21,True),(.104,30,False)):
            with self.subTest(elapsed=elapsed,error=error):
                self.check.clear()
                self.check.update(0.,(100,200),(100,200+error))
                for i in range(1,5):
                    self.check.update(i*.020,(100,200),None)
                self.assertEqual(self.check.update(elapsed,(100,200),(100,200)),expected)

    def test_missing_forecast_suppresses_warning_even_on_miss_or_turn(self):
        for i in range(5):
            self.check.update(i*.020,(100,200),(140,200))
        self.assertFalse(self.check.update(.100,(180,200),None))

    def test_reset_and_discontinuity_forget_both_histories(self):
        for end in ("clear","gap","lost","timestamp"):
            with self.subTest(end=end):
                self.check.clear()
                for i in range(5):
                    self.check.update(i*.020,(100,200),(140,200))
                t = .100
                if end=="clear":
                    self.check.clear()
                elif end=="gap":
                    t = .120
                elif end=="lost":
                    self.assertFalse(self.check.update(.090,None,None))
                else:
                    self.assertFalse(self.check.update(float("nan"),(100,200),None))
                self.assertFalse(self.check.update(t,(190,200),(190,200)))


if __name__=="__main__":
    unittest.main()
