"""Synthetic D5 crops and a fake ONNX session. No recordings or weights."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
from balloon_detector import Detector


def tensor(shape):
    return SimpleNamespace(name="pixels",shape=shape,type="tensor(float)")


class BalloonDetectorTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((1080,1920,3),np.uint8)
        self.rt = Mock()
        self.session = self.rt.InferenceSession.return_value
        self.session.get_inputs.return_value = [tensor([1,3,192,192])]
        self.session.get_outputs.return_value = [tensor([1,300,6])]
        self.rows = np.zeros((1,300,6),np.float32)
        self.session.run.return_value = [self.rows]
        fake = patch.dict(sys.modules,onnxruntime=self.rt)
        fake.start()
        self.addCleanup(fake.stop)
        self.detector = Detector(Path("balloon.onnx"))

    def test_cpu_budget(self):
        options = self.rt.SessionOptions.return_value
        self.rt.InferenceSession.assert_called_once_with(
            "balloon.onnx",options,providers=["CPUExecutionProvider"])
        self.assertEqual((options.intra_op_num_threads,options.inter_op_num_threads),(2,1))
        options.add_session_config_entry.assert_has_calls([
            call("session.intra_op.allow_spinning","0"),
            call("session.inter_op.allow_spinning","0")],any_order=True)

    def test_static_schema_required(self):
        for inputs,outputs in (([],[tensor([1,300,6])]),
                               ([tensor([1,3,None,192])],[tensor([1,300,6])]),
                               ([tensor([1,3,192,192])],[tensor([1,6,300])])):
            self.session.get_inputs.return_value = inputs
            self.session.get_outputs.return_value = outputs
            with self.assertRaises(ValueError):
                Detector("balloon.onnx")
        self.session.get_outputs.return_value = [tensor([1,300,6])]
        self.session.get_outputs.return_value[0].type = "tensor(float16)"
        with self.assertRaises(ValueError):
            Detector("balloon.onnx")

    def test_rgb_area_average_and_native_subpixel_box(self):
        # (769,349) is the top left of the 384-square centered at (961,541).
        self.image[349,769] = (40,80,120)
        self.image[731:733,1151:1153] = (255,0,0)
        self.rows[0,0] = (70.25,60,121,132,.75,0)
        self.assertEqual(self.detector(self.image,(961,541)),[(960.25,541.,101.5,144.,.75)])
        names,feed = self.session.run.call_args.args
        self.assertIsNone(names)
        blob = feed["pixels"]
        self.assertEqual(blob.dtype,np.float32)
        expected = np.zeros((1,3,192,192),np.float32)
        expected[0,:,0,0] = np.array([30,20,10])/255
        expected[0,2,-1,-1] = 1
        np.testing.assert_allclose(blob,expected,rtol=1e-6)

    def test_edges_shift_crop_without_padding(self):
        self.rows[0,0] = (0,0,192,192,1,0)
        for point,center in (((0,0),(192,192)),((1919,0),(1728,192)),
                             ((0,1079),(192,888)),((1919,1079),(1728,888))):
            with self.subTest(point=point):
                self.assertEqual(self.detector(self.image,point),[(*center,384,384,1.)])

    def test_filter_before_nms_and_return_score_order(self):
        self.rows[0,:6] = [
            (0,0,30,50,.25,0), (10,0,40,50,.75,0),  # IoU exactly .5
            (11,0,41,50,.5,0), (10,0,40,50,1,1),
            (100,90,145,130,.249,0), (9,-1,40,50,1,0)]
        self.assertEqual(self.detector(self.image,(1,1)),[
            (50,50,60,100,.75),(30,50,60,100,.25)])

    def test_bad_rows_never_supply_a_box(self):
        bad = [(0,0,1,1,1.1,0),(12,0,12,5,.5,0),(4,6,10,1,.5,0),
               (0,0,193,30,.5,0),(5,1,6,199,.5,0),(0,0,1,1,.5,.1)]
        self.rows[0,:len(bad)] = bad
        for i,val in enumerate((np.nan,np.inf,-np.inf)):
            rows = self.rows[0,10+6*i:16+6*i]
            rows[:] = (40,50,60,70,.5,0)
            np.fill_diagonal(rows,val)
        self.assertEqual(self.detector(self.image,(960,540)),[])

    def test_invalid_input_never_reaches_session(self):
        for point in ((-1,1),(1920,1),(1,1080),(np.nan,1),(1,3.5)):
            with self.assertRaises(ValueError):
                self.detector(self.image,point)
        for image in (self.image[::2],self.image[:,:,0],self.image.view(np.int8)):
            with self.assertRaises(ValueError):
                self.detector(image,(1,1))
        self.session.run.assert_not_called()

    def test_bad_runtime_tensor_is_an_error_even_if_metadata_looks_valid(self):
        for rows in (self.rows[:,:20],self.rows.astype(np.float16)):
            self.session.run.return_value = [rows]
            with self.assertRaises(ValueError):
                self.detector(self.image,(960,540))


if __name__=="__main__":
    unittest.main()
