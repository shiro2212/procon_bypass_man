"""Synthetic arrays and mocks only. Never import live camera frameworks."""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
import capture


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.av, self.cm, self.cv, self.dispatch = (MagicMock() for _ in range(4))
        self.frames = capture.LiveCapture()
        self.device = MagicMock()
        self.device.localizedName.return_value = capture.NAME
        self.session = self.av.AVCaptureSession.alloc().init()
        self.output = self.av.AVCaptureVideoDataOutput.alloc().init()
        self.delegate = MagicMock()
        self.auth = self.av.AVCaptureDevice
        self.auth.authorizationStatusForMediaType_.return_value = self.av.AVAuthorizationStatusAuthorized
        self.auth.devicesWithMediaType_.return_value = [self.device]
        self.video = self.av.AVCaptureDeviceInput.deviceInputWithDevice_error_
        self.video.return_value = (MagicMock(), None)
        self.cv.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange = 1
        self.cv.kCVPixelFormatType_420YpCbCr8BiPlanarFullRange = 2
        self.cv.kCVPixelFormatType_422YpCbCr8 = 3
        self.cv.kCVPixelFormatType_422YpCbCr8_yuvs = 4
        self.cv.kCVPixelFormatType_32BGRA = 5
        self.output.availableVideoCVPixelFormatTypes.return_value = [1, 3, 4]
        self.cv.CVPixelBufferLockBaseAddress.return_value = 0
        self.cv.CVPixelBufferGetPixelFormatType.return_value = 1
        self.buf = bytearray(range(16))
        for suffix in ("", "OfPlane"):
            getattr(self.cv, "CVPixelBufferGetWidth" + suffix).return_value = 3
            getattr(self.cv, "CVPixelBufferGetHeight" + suffix).return_value = 2
            getattr(self.cv, "CVPixelBufferGetBytesPerRow" + suffix).return_value = 8
            ptr = getattr(self.cv, "CVPixelBufferGetBaseAddress" + suffix).return_value
            ptr.as_buffer.return_value = memoryview(self.buf)
        self.cm.CMTimeGetSeconds.side_effect = float
        self.cm.CMSampleBufferGetPresentationTimeStamp.side_effect = lambda sample: sample
        # Override every native framework, even on macOS with real PyObjC installed.
        for mock in (patch.dict(sys.modules, AVFoundation=self.av, CoreMedia=self.cm,
                                Quartz=self.cv, dispatch=self.dispatch),
                     patch.object(capture, "_delegate_class", return_value=self.delegate),
                     patch.object(sys, "argv", ["test", "--live"])):
            mock.start()
            self.addCleanup(mock.stop)

    def test_opt_in(self):
        with patch.object(sys, "argv", ["test"]):
            with self.assertRaisesRegex(RuntimeError, "--live"):
                self.frames.__enter__()
        self.auth.authorizationStatusForMediaType_.assert_not_called()
        self.auth.requestAccessForMediaType_completionHandler_.assert_not_called()

    def test_denied(self):
        self.auth.authorizationStatusForMediaType_.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "ターミナル"):
            self.frames.__enter__()
        self.auth.requestAccessForMediaType_completionHandler_.assert_not_called()
        self.video.assert_not_called()

    def test_prompt_mock_only(self):
        self.auth.authorizationStatusForMediaType_.return_value = self.av.AVAuthorizationStatusNotDetermined
        request = self.auth.requestAccessForMediaType_completionHandler_
        request.side_effect = lambda kind, done: done(True)
        with self.frames:
            self.assertEqual(request.call_args.args[0], self.av.AVMediaTypeVideo)
            self.video.assert_called_once_with(self.device, None)

    def test_exact_match_only(self):
        for name in ("Other", capture.NAME + " ", capture.NAME.lower()):
            self.device.localizedName.return_value = name
            with self.assertRaises(RuntimeError):
                self.frames.__enter__()
        self.device.localizedName.return_value = capture.NAME
        self.auth.devicesWithMediaType_.return_value = [self.device, self.device]
        with self.assertRaises(RuntimeError):
            self.frames.__enter__()
        self.video.assert_not_called()

    def test_sanitized_init_failure(self):
        self.session.startRunning.side_effect = Exception("private-id")
        with self.assertRaises(RuntimeError) as caught:
            self.frames.__enter__()
        self.assertNotIn("private-id", str(caught.exception))
        self.session.stopRunning.assert_called_once()
        self.output.setSampleBufferDelegate_queue_.assert_called_with(None, None)

    def test_prefer_60(self):
        supported = MagicMock()
        supported.minFrameRate.return_value = 30
        supported.maxFrameRate.return_value = 60
        self.device.activeFormat().videoSupportedFrameRateRanges.return_value = [supported]
        with self.frames:
            self.session.setSessionPreset_.assert_called_once_with(self.av.AVCaptureSessionPreset1920x1080)
            self.cm.CMTimeMake.assert_called_once_with(1000, 60000)
            self.device.lockForConfiguration_.assert_not_called()
            self.device.setActiveFormat_.assert_not_called()
        self.session.stopRunning.assert_called_once()

    def test_pts_queue_drop_timeout_and_copy(self):
        with self.frames as source:
            for i in range(10):
                source._sample(0.25 + i / 60, 7.5 + i / 60)
            self.assertEqual(source.dropped, 2)
            self.buf[:] = bytes(16)
            for i in range(2, 10):
                pts, received, gray = source.read()
                self.assertEqual((pts, received), (0.25 + i / 60, 7.5 + i / 60))
                self.assertEqual(gray.dtype, np.uint8)
                np.testing.assert_array_equal(gray, [[0, 1, 2], [8, 9, 10]])
            with self.assertRaisesRegex(RuntimeError, "途切"):
                source.read(timeout=0)
        with self.assertRaises(RuntimeError):
            source.read(timeout=0)

    def test_preview_latest_does_not_clear_drop_history(self):
        with self.frames as source:
            for i in range(10):
                source._sample(3.0+i/60,3.009+i/60)
            pts,received,_=source.read(latest=True)
            self.assertAlmostEqual(pts,3.15)
            self.assertEqual(source.dropped,2)
            self.assertFalse(source.trim_ready(received,received+.005))
            self.assertTrue(source.trim_ready(received,received+.005,dropped_at_start=2))
            self.assertFalse(source.trim_ready(received,received+.030,dropped_at_start=2))
            source.dropped+=1
            self.assertFalse(source.trim_ready(received,received+.005,dropped_at_start=2))
            with self.assertRaises(RuntimeError):
                source.read(timeout=0,latest=True)

    def test_reject_invalid_timestamp(self):
        with self.frames as source:
            source._sample(1.0, 2.0)
            source._sample(float("nan"), 2.1)
            with self.assertRaises(RuntimeError):
                source.read(timeout=0)

    def test_packed_luma_and_unlock(self):
        for fmt, offset in ((3, 1), (4, 0)):
            self.cv.CVPixelBufferGetPixelFormatType.return_value = fmt
            gray = capture._gray(self.cv, object())
            np.testing.assert_array_equal(gray, np.array([[0, 2, 4], [8, 10, 12]]) + offset)
        self.cv.CVPixelBufferGetPixelFormatType.return_value = 99
        with self.assertRaises(ValueError):
            capture._gray(self.cv, object())
        self.assertEqual(self.cv.CVPixelBufferUnlockBaseAddress.call_count, 3)


if __name__ == "__main__":
    unittest.main()
