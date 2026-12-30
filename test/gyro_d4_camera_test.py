"""Synthetic geometry and scene cuts. No camera, saved frames or controller."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from camera import displacement, prepare


def texture(seed):
    a = np.random.default_rng(seed).integers(0,256,(270,480),dtype=np.uint8)
    return cv.cvtColor(cv.resize(a,(1920,1080)),cv.COLOR_GRAY2BGR)


def shift(a, dx, dy):
    return cv.warpAffine(a,np.float32([[1,0,dx],[0,1,dy]]),(1920,1080))


class CameraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cls.a,cls.b = texture(78),texture(23)
        cls.pos = (980.,495.,95.)

    def test_signed_subpixel_motion_and_static_background(self):
        before = self.a.copy()
        for delta in ((0,0),(2.45,1.5),(14,-15),(-28,17)):
            b = shift(self.a,*delta)
            for x,y,h in (self.pos,(545,410,180),(1370,619,115)):
                with self.subTest(delta=delta,x=x):
                    found = displacement(self.a,b,x,y,h)
                    self.assertIsNotNone(found)
                    np.testing.assert_allclose(found,delta,atol=.16)
        np.testing.assert_array_equal(before,self.a)

    def test_preparation_matches_inline_and_does_not_leak_across_pairs(self):
        b = shift(self.a,3.5,-4)
        expected = displacement(self.a,b,*self.pos)
        ready = prepare(self.a,*self.pos)
        with patch.object(cv,"goodFeaturesToTrack",side_effect=AssertionError):
            self.assertEqual(displacement(self.a,b,*self.pos,prepared=ready),expected)
        for stale in (prepare(self.b,*self.pos),prepare(self.a,550,410,180)):
            with patch("camera.prepare",wraps=prepare) as again:
                self.assertEqual(displacement(self.a,b,*self.pos,prepared=stale),expected)
                again.assert_called_once()

    def test_failed_preparation_is_missing_even_if_next_frame_is_good(self):
        with patch.object(cv,"goodFeaturesToTrack",side_effect=cv.error("no features")):
            failed = prepare(self.a,*self.pos)
        self.assertIsNone(displacement(self.a,self.a,*self.pos,prepared=failed))

    def test_moving_balloon_hud_and_avatar_do_not_steer_the_fit(self):
        b = shift(self.a,-3,4)
        for i,j,k,l in ((430,560,940,1020),(0,138,0,1920),(638,950,765,1140),
                        (832,1000,1560,1910)):
            b[i:j,k:l] = self.b[i:j,k:l]
        np.testing.assert_allclose(displacement(self.a,b,*self.pos),(-3,4),atol=.18)

    def test_modest_local_zoom_and_rotation(self):
        x,y,h = self.pos
        m = cv.getRotationMatrix2D((x,y),.45,1.006)
        m[:,2] += [4.5,-3.]
        b = cv.warpAffine(self.a,m,(1920,1080))
        np.testing.assert_allclose(displacement(self.a,b,x,y,h),(4.5,-3.),atol=.3)

    def test_no_extrapolation_on_flat_one_sided_or_excluded_surfaces(self):
        blank = np.zeros_like(self.a)
        self.assertIsNone(displacement(blank,blank,*self.pos))
        for i,j,k,l in ((420,570,939,1021),(0,1080,0,830),(0,138,0,1920)):
            a = blank.copy()
            a[i:j,k:l] = self.a[i:j,k:l]
            self.assertIsNone(displacement(a,shift(a,2,1),*self.pos))

    def test_parallax_scene_cut_and_large_displacement(self):
        for dx in (2,8,25):
            b = shift(self.a,dx,0)
            b[:,:960] = shift(self.a,-dx,0)[:,:960]
            self.assertIsNone(displacement(self.a,b,*self.pos))
        self.assertIsNone(displacement(self.a,self.b,*self.pos))
        self.assertIsNone(displacement(self.a,shift(self.a,95,0),*self.pos))

    def test_geometry_and_color_format(self):
        for bad in (None,self.a[:,:,1],self.a[::2],self.a.astype(float)):
            with self.assertRaises(ValueError):
                displacement(bad,self.b,*self.pos)
        for bad in ((1,1,0),(-1,5,90),(True,1,1),(0,float("nan"),92),(0,1080,95)):
            with self.assertRaises(ValueError):
                displacement(self.a,self.b,*bad)


def pair(dx, seed=29):
    rng = np.random.default_rng(seed)
    samples = rng.integers(0,110,(270,480),dtype=np.uint8)
    texture = cv.cvtColor(cv.resize(samples,(1920,1080)),cv.COLOR_GRAY2BGR)
    texture[390:,:,0] += 120
    image = np.roll(texture,dx,axis=1)
    image[390:] = np.roll(texture[390:],-dx,axis=1)
    return texture,image


class UpperWall(unittest.TestCase):
    def test_wall_can_disagree_with_foreground(self):
        a,b = pair(5)
        np.testing.assert_allclose(displacement(a,b,480,283,70),(5,0),atol=.2)

    def test_decline_fast_pan(self):
        a,b = pair(14)
        self.assertIsNone(displacement(a,b,480,283,70))

    def test_no_rail_model_for_large_target(self):
        a,b = pair(5)
        self.assertIsNone(displacement(a,b,480,283,160))

if __name__ == '__main__':
    cv.setNumThreads(2)
    unittest.main()
