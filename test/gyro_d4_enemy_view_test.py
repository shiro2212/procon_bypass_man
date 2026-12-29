"""Use synthetic BGR pixels only. No display, recording or capture device."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_view import HEIGHT, TOP, render


def observation(**changes):
    record = dict(id=1,box=(810,435,990,645),score=.87,center=(900,540),
                  confirmed=True,prediction=(1125,540),caution=False,
                  trail=((675,540),(780,540),(900,540)))
    return SimpleNamespace(**(record|changes))


class EnemyViewTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((1080,1920,3),41,np.uint8)

    def draw(self,*rows):
        return render(self.image,iter(rows),index=1200,pts=20.001)

    def test_empty_frame_is_clean_even_after_tracking(self):
        self.draw(observation())
        out = self.draw()
        self.assertEqual(out.shape,(848,1280,3))
        self.assertFalse(np.shares_memory(self.image,out))
        self.assertTrue(np.all(self.image==41))
        self.assertTrue(np.all(out[TOP:TOP+HEIGHT]==41))
        for image in (self.image[:720],self.image[:,:,0],self.image.astype(np.float32)):
            with self.assertRaises(ValueError):
                render(image,[],pts=1,index=60)

    def test_tracked_geometry_and_warning_are_in_source_coordinates(self):
        out = self.draw(observation())[TOP:TOP+HEIGHT]
        # Box, history, center ring, forecast vertex.
        for x,y in ((540,290),(450,360),(606,360),(764,360)):
            self.assertFalse(np.all(out[y,x]==41))
        warned = self.draw(observation(caution=True))[TOP:TOP+HEIGHT]
        np.testing.assert_array_equal(out[:,:728],warned[:,:728])
        self.assertFalse(np.array_equal(out[:,728:],warned[:,728:]))
        stationary = self.draw(observation(prediction=(900,540)))
        self.assertEqual(stationary.shape,(848,1280,3))

    def test_tentative_never_carries_motion_or_forecast(self):
        a = self.draw(observation(confirmed=False,trail=(),prediction=None))
        b = self.draw(observation(confirmed=False,caution=True))
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.all(a[TOP+360,600]==41))
        self.assertTrue(np.all(a[TOP+360,450]==41))
        self.assertTrue(np.all(a[TOP+360,750]==41))
        self.assertFalse(np.array_equal(a[:TOP],self.draw(observation())[:TOP]))

    def test_d4_only_keeps_color_and_forecast_but_dashes_the_edges(self):
        measured = self.draw(observation())
        estimated = self.draw(observation(gap=1,score=None))
        for x in (600,750):
            roi = np.s_[TOP+330:TOP+390,x-20:x+20]
            np.testing.assert_array_equal(estimated[roi],measured[roi])
        self.assertFalse(np.all(estimated[TOP+290,557]==41))
        self.assertTrue(np.all(estimated[TOP+290,564]==41))
        self.assertFalse(np.all(measured[TOP+290,564]==41))
        np.testing.assert_array_equal(measured,self.draw(observation(gap=0)))

    @patch("enemy_view._text")
    def test_mixed_header_and_d4_gap_age(self,text):
        self.draw(observation(id=4,gap=3,score=None),observation(id=5,prediction=None))
        strings = [c.args[1] for c in text.call_args_list]
        self.assertIn("#4",strings)
        self.assertIn("D4 +3",strings)
        self.assertIn("87%",strings)
        i = strings.index("FRAME")
        self.assertEqual(strings[i+2:i+10],
                         ["YOLO","1","D4 ONLY","1","TRACKS","2","FORECASTS","1"])

    def test_multiple_ids_and_borders_do_not_overwrite_bars(self):
        a = self.draw(observation())
        b = self.draw(observation(id=2))
        self.assertFalse(np.array_equal(a[TOP+290,540],b[TOP+290,540]))
        border = observation(id=2,center=(1890,1050),box=(1860,1020,1920,1080),
                             prediction=(1919,1079),trail=())
        both = self.draw(observation(),border)
        self.assertFalse(np.array_equal(a[:TOP],both[:TOP]))
        self.assertFalse(np.all(both[TOP+680,1240]==41))
        np.testing.assert_array_equal(a[TOP+HEIGHT:],both[TOP+HEIGHT:])
        top = self.draw(observation(center=(18,18),box=(0,0,36,36),prediction=(0,0)))
        np.testing.assert_array_equal(a[:TOP],top[:TOP])


if __name__=="__main__":
    unittest.main()
