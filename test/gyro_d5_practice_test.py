"""Offline D5 visual interlocks. No capture device or recorded pixels."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

examples = Path(__file__).resolve().parents[1]/"examples"
sys.path[:0] = [str(examples/"gyro_d5"),str(examples/"gyro_d4")]
from gyro_d4_scale_test import scene
import practice
from practice import Practice, verify_slim, verify_torso
from outline import snap_center


def lobby_image():
    frame = np.zeros((1080,1920,3),np.uint8)
    for y,x,label in [(962,1730,"menu"),(1038,1686,"option")]:
        cv.putText(frame,label,(x,y),cv.FONT_HERSHEY_SIMPLEX,.8,(230,230,230),2)
    return frame


def source(frame):
    yield 344.887,frame


class PracticeTest(unittest.TestCase):
    def test_wrong_recording_cannot_become_a_reference(self):
        with patch("practice.recording",return_value=source(lobby_image())):
            with self.assertRaises(ValueError):
                Practice(Path("unrelated.mp4"))

    def test_must_see_both_labels_at_fixed_positions_on_every_frame(self):
        frame = lobby_image()
        digests = tuple(sha256(t.tobytes()).hexdigest() for t in practice._labels(frame))
        with patch("practice.recording",return_value=source(frame)), patch("practice._LABELS",digests):
            gate = Practice(Path("trial.mp4"))
        self.assertTrue(gate.lobby(frame))
        for y in (932,1004):
            covered = frame.copy()
            covered[y:y+48] = 0
            self.assertFalse(gate.lobby(covered))
        self.assertFalse(gate.lobby(frame//4))
        self.assertFalse(gate.lobby(np.roll(frame,15,axis=1)))
        self.assertFalse(gate.lobby(frame[::2,::2]))
        self.assertFalse(gate.lobby(None))

    def test_only_shifted_click_on_same_frontal_torso_can_extend_radius(self):
        center = 960,540
        frame = scene("front",160,*center)
        click = 986,540
        with self.assertRaises(ValueError):
            snap_center(frame,click)  # default D4
        self.assertEqual(snap_center(frame,click,torso_check=verify_torso),center)
        for h,n,point in ((160,4,(997,540)),(160,3,click),(160,5,click),(80,4,click)):
            with self.subTest(h=h,n=n,point=point),self.assertRaises(ValueError):
                snap_center(scene("front",h,*center,n),point,torso_check=verify_torso)

    def test_offset_cannot_cross_a_foreign_label_or_light_pixel(self):
        labels = np.ones((100,80),np.int32)
        labels[49,35:54] = 0
        image = np.zeros((1080,1920,3),np.uint8)
        args = image,(980,540),(960,540),100,labels,1,49,45
        with patch.object(Practice,"yellow",return_value=True):
            self.assertTrue(verify_torso(*args))
            labels[49,50] = 2
            self.assertFalse(verify_torso(*args))
            labels[49,50] = 0
            image[540,980] = 255
            self.assertFalse(verify_torso(*args))
            image[540,980] = 0
            labels[49,45:] = 0
            self.assertFalse(verify_torso(*args))

    def test_slim_body_requires_the_extra_verifier_and_is_never_auto_selected(self):
        from follow import Seed, observe
        frame = np.full((1080,1920,3),42,np.uint8)
        point = 960,540
        cv.ellipse(frame,point,(17,40),0,0,360,(22,186,202),-1)
        for j in range(4):
            cv.ellipse(frame,(960,521+j*9),(10,2),0,0,360,(26,22,30),-1)
        def select(pos,verify):
            obs = observe(iter([(1.,frame)]),0,Seed(*pos),verify_slim=verify)
            return next(obs).center
        with self.assertRaises(ValueError):
            select(point,None)
        self.assertEqual(select(point,verify_slim),point)
        with self.assertRaises(ValueError):
            select((900,540),verify_slim)
        frame[536:543,946:974] = (22,186,202)
        with self.assertRaises(ValueError):
            select(point,verify_slim)

    def test_slim_outline_requires_measured_ends_and_four_center_bands(self):
        pos = 960,540
        frame = scene("front",80,*pos)
        self.assertTrue(verify_slim(frame,pos,80))
        for n in (0,3,5):
            self.assertFalse(verify_slim(scene("front",80,*pos,n),pos,80))
        self.assertFalse(verify_slim(scene("front",120,*pos),pos,120))
        for missing in ("extent","band_span"):
            with patch("practice."+missing,return_value=None):
                self.assertFalse(verify_slim(frame,pos,80))
        with patch("practice.four_bands",return_value=False):
            self.assertFalse(verify_slim(frame,pos,80))
        frame[570:590] = 0
        self.assertFalse(verify_slim(frame,pos,80))

    def test_track_only_a_yellow_four_band_body(self):
        for h in (64,145,220,320):
            for n in (0,3,4,5):
                frame = scene("front",h,960,540,n)
                self.assertEqual(Practice.yellow(frame,(960,540),h),n==4)
        frame = scene("front",160,960,540)
        tile = frame[440:640,880:1040]
        body = tile[:,:,1]==186
        for color in ((74,8,46),(25,210,80),(20,80,225),(130,130,130)):
            tile[body] = color
            self.assertFalse(Practice.yellow(frame,(960,540),160))

    def test_ambiguous_or_covered_target_cannot_be_used(self):
        frame = scene("front",160,960,540)
        frame[:,1008:] = scene("front",160,1056,540)[:,1008:]
        self.assertFalse(Practice.yellow(frame,(960,540),160))
        frame = scene("front",160,960,540)
        frame[478:558,920:1000] = 0
        self.assertFalse(Practice.yellow(frame,(960,540),160))

    def test_bounds(self):
        frame = scene("front",160,960,540)
        for center,h in [(None,160),((960,540),None),((960,540),float("nan")),
                         ((960,540),450),((40,540),160),((960,1010),160)]:
            self.assertFalse(Practice.yellow(frame,center,h))
        self.assertFalse(Practice.yellow(frame.astype(np.float32),(960,540),160))


if __name__=="__main__":
    unittest.main()
