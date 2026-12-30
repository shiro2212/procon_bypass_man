"""Exact agreement on synthetic camera motion and rejected backgrounds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live  # sets the same D4 import path as the simulated trial
from balloon_motion import accelerated
from camera import displacement, parallel_motion, prepare
from gyro_d4_camera_test import pair, shift, texture


class BackgroundFlow(unittest.TestCase):
    def test_scope_ends_even_on_failure(self):
        self.assertFalse(parallel_motion.get())
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaises(ValueError),accelerated():
                with accelerated():
                    self.assertTrue(parallel_motion.get())
                self.assertTrue(parallel_motion.get())
                self.assertFalse(pool.submit(parallel_motion.get).result())
                raise ValueError("end of frame")
        self.assertFalse(parallel_motion.get())

    def compare(self,a,b,pos):
        ready = prepare(a,*pos)
        expected = displacement(a,b,*pos,prepared=ready)
        with accelerated():
            self.assertEqual(displacement(a,b,*pos,prepared=ready),expected)
            pending = prepare(a,*pos,precompute=True)
            self.assertEqual(displacement(a,b,*pos,prepared=pending),expected)
        return expected

    def test_subpixel_and_large_motion(self):
        a = texture(453)
        for dx,dy in ((0,0),(1.25,-3.125),(-21,14),(71,-11)):
            b = shift(a,dx,dy)
            for pos in ((980.25,495.,95.),(564.,287.5,66.),(1150.,362.,155.)):
                with self.subTest(dx=dx,dy=dy,pos=pos):
                    result = self.compare(a,b,pos)
                    if dx==0:
                        self.assertIsNotNone(result)

    def test_parallax_and_rejections(self):
        pos = (480,283,70)
        for dx in (5,14):
            a,b = pair(dx)
            found = self.compare(a,b,pos)
            if dx==5:
                self.assertIsNotNone(found)
            else:
                self.assertIsNone(found)
        self.assertIsNone(self.compare(a,np.zeros_like(a),pos))
        self.assertIsNone(self.compare(a,texture(45),pos))


if __name__=="__main__":
    unittest.main()
