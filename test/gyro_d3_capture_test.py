"""Offline CoreVideo buffers. No macOS frameworks, camera or controller."""
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "examples"
sys.path[:0] = [str(ROOT/"gyro_d1"), str(ROOT/"gyro_d3")]
import capture
from balloon import detect


def buffer(rows):
    ptr = MagicMock()
    ptr.as_buffer.side_effect = lambda size: memoryview(rows).cast("B")[:size]
    return ptr


class CaptureColorTests(unittest.TestCase):
    def setUp(self):
        self.source = source = capture.LiveCapture(color=True)
        self.addCleanup(source.close)
        source._accepting = True
        source._cm = cm = MagicMock()
        cm.CMTimeGetSeconds.side_effect = float
        cm.CMSampleBufferGetPresentationTimeStamp.side_effect = lambda sample: sample
        self.core = source._cv = core = MagicMock()
        core.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange = 1
        core.kCVPixelFormatType_420YpCbCr8BiPlanarFullRange = 2
        core.kCVPixelFormatType_422YpCbCr8 = 3
        core.kCVPixelFormatType_422YpCbCr8_yuvs = 4
        core.kCVPixelFormatType_32BGRA = 5
        core.CVPixelBufferLockBaseAddress.return_value = 0

    def nv12(self, y, uv, full=False):
        core = self.core
        core.CVPixelBufferGetPixelFormatType.return_value = 2 if full else 1
        core.CVPixelBufferGetPlaneCount.return_value = 2
        h, w = y.shape
        # Padded strides can differ between the luma and chroma planes.
        rows = np.pad(y, ((0,0),(0,7)), constant_values=192)
        chroma = np.pad(uv, ((0,0),(0,4)), constant_values=17)
        pointers = buffer(rows), buffer(chroma)
        core.CVPixelBufferGetWidthOfPlane.side_effect = lambda _, i: w >> i
        core.CVPixelBufferGetHeightOfPlane.side_effect = lambda _, i: h >> i
        core.CVPixelBufferGetBytesPerRowOfPlane.side_effect = lambda _, i: (w+7,w+4)[i]
        core.CVPixelBufferGetBaseAddressOfPlane.side_effect = lambda _, i: pointers[i]
        return rows, chroma

    def packed(self, fmt, pixels):
        h,w,step = pixels.shape
        rows = np.pad(pixels.reshape(h,w*step), ((0,0),(0,5)), constant_values=17)
        core = self.core
        core.CVPixelBufferGetPixelFormatType.return_value = fmt
        core.CVPixelBufferGetWidth.return_value = w
        core.CVPixelBufferGetHeight.return_value = h
        core.CVPixelBufferGetBytesPerRow.return_value = w*step+5
        core.CVPixelBufferGetBaseAddress.return_value = buffer(rows)
        return rows

    def test_preview_newest_and_no_stale_color(self):
        source = self.source
        for i in range(capture.QUEUE_SIZE+2):
            y = np.full((2,4), 30+i*8, np.uint8)
            uv = np.array([[90+i,200-i,128,128]], np.uint8)
            rows,chroma = self.nv12(y,uv)
            source._sample(8+i/60,8.005+i/60)
            rows[:] = chroma[:] = 0
        pts,received,gray,bgr = source.read_color(latest=True)
        self.assertEqual((pts,received),(8+i/60,8.005+i/60))
        np.testing.assert_array_equal(gray,y)
        expected = cv.cvtColor(np.vstack([y,uv]),cv.COLOR_YUV2BGR_NV12)
        np.testing.assert_array_equal(bgr,expected)
        self.assertEqual(source.dropped,2)
        self.assertFalse(source.trim_ready(received,received+.002))
        self.assertTrue(source.trim_ready(received,received+.002,dropped_at_start=2))
        with self.assertRaises(ValueError):
            source.bgr_for(received-.016)
        with self.assertRaises(RuntimeError):
            source.read(timeout=0)
        with self.assertRaises(ValueError):
            source.bgr_for(received)

    def test_gray_consumer_defers_conversion_and_pairs_by_read(self):
        source = self.source
        self.nv12(np.full((2,4),16,np.uint8), np.full((1,4),128,np.uint8))
        with patch.object(capture, "_bgr", side_effect=AssertionError):
            source._sample(1,1.01)
            self.nv12(np.full((2,4),235,np.uint8), np.full((1,4),128,np.uint8))
            source._sample(1.016,1.026)
            _,first,gray = source.read()
        np.testing.assert_array_equal(gray,16)
        np.testing.assert_array_equal(source.bgr_for(first),0)
        _,second,_ = source.read()
        with self.assertRaises(ValueError):
            source.bgr_for(first)
        np.testing.assert_array_equal(source.bgr_for(second),255)
        source.close()
        with self.assertRaises(ValueError):
            source.bgr_for(second)

    def test_nv12_full_range_keeps_gray(self):
        y = np.array([[0,255,16,235],[32,200,64,128]],np.uint8)
        self.nv12(y,np.full((1,4),128,np.uint8),full=True)
        self.source._sample(4,4.01)
        _,_,gray,bgr = self.source.read_color()
        np.testing.assert_array_equal(gray,y)
        np.testing.assert_allclose(bgr,np.repeat(y[:,:,None],3,axis=2),atol=1)

    def test_packed_layouts_survive_unlock(self):
        for fmt,offset,code in [(3,1,cv.COLOR_YUV2BGR_UYVY),(4,0,cv.COLOR_YUV2BGR_YUY2),
                                (5,None,cv.COLOR_BGRA2BGR)]:
            with self.subTest(format=fmt):
                pixels = np.random.default_rng(fmt).integers(
                    16,236,(2,4,4 if fmt==5 else 2),np.uint8)
                rows = self.packed(fmt,pixels)
                reference = capture._gray(self.core,object())
                self.source._sample(fmt,fmt+.01)
                rows[:] = 0
                _,_,gray,bgr = self.source.read_color()
                np.testing.assert_array_equal(gray,reference)
                if offset is not None:
                    np.testing.assert_array_equal(gray,pixels[:,:,offset])
                np.testing.assert_array_equal(bgr,cv.cvtColor(pixels,code))

    def test_bad_chroma_fails_closed_and_releases_lock(self):
        self.nv12(np.zeros((2,4),np.uint8),np.zeros((1,4),np.uint8))
        self.source._sample(1,1.01)
        _,first,_ = self.source.read()
        self.core.CVPixelBufferGetBytesPerRowOfPlane.side_effect = lambda _,i: (11,3)[i]
        self.source._sample(1.016,1.026)
        self.assertEqual(self.core.CVPixelBufferUnlockBaseAddress.call_count,2)
        self.assertFalse(self.source.trim_ready(first,first+.02))
        with self.assertRaises(ValueError):
            self.source.bgr_for(first)
        with self.assertRaises(RuntimeError):
            self.source.read_color()

    def test_default_path_never_reads_chroma(self):
        y = np.zeros((2,4),np.uint8)
        self.nv12(y,np.zeros((1,4),np.uint8))
        np.testing.assert_array_equal(capture._gray(self.core,object()),y)
        self.core.CVPixelBufferGetPlaneCount.assert_not_called()
        self.assertEqual(self.core.CVPixelBufferGetBaseAddressOfPlane.call_count,1)
        with self.assertRaises(ValueError):
            capture.LiveCapture().read_color()

    def test_nv12_to_detector(self):
        # Synthetic four-stripe chart near the center of a 1080p frame.
        card = np.full((1080,1920,3),100,np.uint8)
        x,y = 1004,520
        card[y-51:y+51,x-30:x+30] = (30,145,160)
        for row in (y-22,y-10,y+2,y+14):
            card[row-3:row+3,x-12:x+12] = (25,25,25)
        planar = cv.cvtColor(card,cv.COLOR_BGR2YUV_I420)
        u,v = planar[1080:].reshape(2,540,960)
        uv = np.stack([u,v],axis=-1).reshape(540,1920)
        self.nv12(planar[:1080],uv)
        self.source._sample(1.,1.005)
        _,_,gray,bgr = self.source.read_color()
        np.testing.assert_array_equal(gray,planar[:1080])
        box, = detect(bgr,refine=True)
        self.assertLess(np.hypot(box.x-x,box.y-y),2.)


if __name__ == "__main__":
    unittest.main()
