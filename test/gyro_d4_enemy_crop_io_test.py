"""Zoomed ONNX inference on synthetic 1080p frames without model files."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d4"))
from enemy_crop import region
from enemy_io import OnnxEnemy
from enemy_track import Detection


def detector(side=320):
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(shape=[1,3,side,side],name="rgb",type="tensor(float)")]
    session.get_outputs.return_value = [SimpleNamespace(shape=[1,300,6])]
    session.get_modelmeta.return_value.custom_metadata_map = {
        "task":"detect","names":"{0: 'enemy'}","end2end":"True"}
    return OnnxEnemy(session,secondary=True)


class CropIOTest(unittest.TestCase):
    def test_region_switches_size_at_75_source_pixels(self):
        for height,side in ((74.5,640),(75,768)):
            with self.subTest(height=height):
                seed = Detection((830,485-height/2,870,485+height/2),.11)
                self.assertEqual(region(seed),(850-side//2,485-side//2,side,side))

    def test_region_clamps_both_axes_at_each_corner(self):
        for height,side in ((50,640),(90,768)):
            for left,x in ((0,0),(1880,1920-side)):
                for top,y in ((0,0),(1080-height,1080-side)):
                    with self.subTest(side=side,left=left,top=top):
                        seed = Detection((left,top,left+40,top+height),.11)
                        self.assertEqual(region(seed),(x,y,side,side))

    def test_square_input_and_screen_coordinates_for_each_zoom(self):
        for crop,expected in (((500,300,640,640),(700,540,780,660)),
                              ((1152,312,768,768),(1392,600,1488,744))):
            with self.subTest(crop=crop):
                x,y,w,h = crop
                image = np.zeros((1080,1920,3),np.uint8)
                image[y:y+h,x:x+w] = (12,95,210)
                image[y+h//2:y+h,x+w//2:x+w] = (221,65,9)
                model = detector()
                model.session.run.return_value = [np.float32([[[100,120,140,180,.35,0]]])]
                item, = model.crop(image,crop)
                self.assertIsInstance(item,Detection)
                np.testing.assert_allclose(item.box,expected,atol=.001)
                self.assertAlmostEqual(item.score,.35)
                model.session.run.assert_called_once()
                blob = model.session.run.call_args.args[1]["rgb"]
                self.assertEqual(blob.shape,(1,3,320,320))
                self.assertEqual(blob.dtype,np.float32)
                np.testing.assert_allclose(blob[0,:,0,0]*255,[210,95,12],atol=.001)
                np.testing.assert_allclose(blob[0,:,-1,-1]*255,[9,65,221],atol=.001)

    def test_crop_keeps_score_floor_and_rejects_wrong_class_and_cut_boxes(self):
        image = np.zeros((1080,1920,3),np.uint8)
        model = detector()
        # All four clipped boxes would still fit on the full screen.
        model.session.run.return_value = [np.float32([[
            [120,80,144,115,.025,0],[60,90,80,140,.024,0],[50,50,80,90,.85,1],
            [-1,50,20,100,.90,0],[25,-2,67,42,.93,0],
            [291,170,321,205,.90,0],[140,276,164,322,.92,0]]])]
        item, = model.crop(image,(400,200,640,640))
        np.testing.assert_allclose(item.box,(640,360,688,430),atol=.001)
        self.assertAlmostEqual(item.score,.025)

    def test_rejects_non_320_models_before_inference(self):
        image = np.zeros((1080,1920,3),np.uint8)
        for side in (512,640,768,960):
            with self.subTest(side=side):
                model = detector(side)
                with self.assertRaises(ValueError):
                    model.crop(image,(0,0,640,640))
                model.session.run.assert_not_called()

    def test_rejects_invalid_frames_and_regions_before_inference(self):
        model = detector()
        for shape in ((720,1280,3),(1080,1920),(1080,1920,4)):
            with self.subTest(shape=shape),self.assertRaises(ValueError):
                model.crop(np.zeros(shape,np.uint8),(0,0,640,640))
        image = np.zeros((1080,1920,3),np.uint8)
        for crop in ((-1,0,640,640),(0,-1,640,640),(1281,0,640,640),(0,313,768,768),
                     (0,0,640,768),(0,0,640,639),(0,0,512,512),(0,0,0,0)):
            with self.subTest(crop=crop),self.assertRaises(ValueError):
                model.crop(image,crop)
        model.session.run.assert_not_called()


if __name__=="__main__":
    unittest.main()
