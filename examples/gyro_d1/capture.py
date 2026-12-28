"""Opt-in, video-only BU113 capture. Importing this module never opens a device."""
from functools import lru_cache
import math
import queue
import sys
import threading
import time
import weakref

import numpy as np

NAME = "Live Streamer CAP 4K"
# D1 measures only. Absorb occasional processing stalls without blocking
# the capture thread. The prompt independently checks frame freshness.
QUEUE_SIZE = 8
PERMISSION = ("カメラの使用が許可されていません。Macの「システム設定」→「プライバシーと"
              "セキュリティ」→「カメラ」で実行元のターミナルを許可し、ターミナルを"
              "終了・再起動して --live をもう一度実行してください。マイクの許可は不要です。")


class _CaptureError(RuntimeError):
    """Only these fixed messages are safe to display without device identifiers."""


def _authorize(av):
    status = av.AVCaptureDevice.authorizationStatusForMediaType_(av.AVMediaTypeVideo)
    if status == av.AVAuthorizationStatusNotDetermined:
        ready = threading.Event()
        grant = []

        def complete(allowed):
            grant.append(allowed)
            ready.set()

        av.AVCaptureDevice.requestAccessForMediaType_completionHandler_(av.AVMediaTypeVideo, complete)
        if ready.wait(60) and grant[0]:
            return
    if status != av.AVAuthorizationStatusAuthorized:
        raise _CaptureError(PERMISSION)


def _select(devices):
    matches = [device for device in devices if device.localizedName() == NAME]
    if len(matches) != 1:
        raise _CaptureError(f"「{NAME}」を1台だけUSB接続してください。ほかのカメラには切り替えません。")
    return matches[0]


def _formats(cv):
    return (cv.kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            cv.kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            cv.kCVPixelFormatType_422YpCbCr8, cv.kCVPixelFormatType_422YpCbCr8_yuvs,
            cv.kCVPixelFormatType_32BGRA)


def _gray(cv, image):
    """Copy the Y plane before unlocking. Respect row padding and packed 4:2:2."""
    flag = cv.kCVPixelBufferLock_ReadOnly
    if image is None or cv.CVPixelBufferLockBaseAddress(image, flag) != 0:
        raise ValueError
    try:
        fmt = cv.CVPixelBufferGetPixelFormatType(image)
        nv12, full, uyvy, yuyv, bgra = _formats(cv)
        if fmt in (nv12, full):
            h = cv.CVPixelBufferGetHeightOfPlane(image, 0)
            w = cv.CVPixelBufferGetWidthOfPlane(image, 0)
            stride = cv.CVPixelBufferGetBytesPerRowOfPlane(image, 0)
            base = cv.CVPixelBufferGetBaseAddressOfPlane(image, 0)
            step = 1
        elif fmt in (uyvy, yuyv, bgra):
            h = cv.CVPixelBufferGetHeight(image)
            w = cv.CVPixelBufferGetWidth(image)
            stride = cv.CVPixelBufferGetBytesPerRow(image)
            base = cv.CVPixelBufferGetBaseAddress(image)
            step = 4 if fmt == bgra else 2
        else:
            raise ValueError
        if min(h, w) <= 0 or stride < step * w:
            raise ValueError
        rows = np.frombuffer(base.as_buffer(stride * h), np.uint8).reshape(h, stride)
        if fmt == bgra:
            # Color conversion only. All device access is through AVFoundation.
            import cv2
            return cv2.cvtColor(rows[:, :4 * w].reshape(h, w, 4), cv2.COLOR_BGRA2GRAY)
        return rows[:, (1 if fmt == uyvy else 0):w * step:step].copy()
    finally:
        cv.CVPixelBufferUnlockBaseAddress(image, flag)


def _prefer_60(device, connection, cm):
    # Connection-local, never lock or reconfigure the capture card itself.
    try:
        rates = device.activeFormat().videoSupportedFrameRateRanges()
        for ticks in (1000, 1001):
            hz = 60000 / ticks
            if any(r.minFrameRate() <= hz <= r.maxFrameRate() for r in rates):
                duration = cm.CMTimeMake(ticks, 60000)
                if connection.isVideoMinFrameDurationSupported():
                    connection.setVideoMinFrameDuration_(duration)
                if connection.isVideoMaxFrameDurationSupported():
                    connection.setVideoMaxFrameDuration_(duration)
                break
    except Exception:
        # These optional connection selectors vary by OS and capture driver.
        # Downstream timing always uses actual sample timestamps.
        pass


@lru_cache(maxsize=1)
def _delegate_class():
    import objc
    from Foundation import NSObject
    protocol = objc.protocolNamed("AVCaptureVideoDataOutputSampleBufferDelegate")

    class GyroD1BU113Sink(NSObject, protocols=[protocol]):
        def captureOutput_didOutputSampleBuffer_fromConnection_(self, output, sample, connection):
            received = time.monotonic()
            owner = self.owner()
            if owner is not None:
                owner._sample(sample, received)

        def captureOutput_didDropSampleBuffer_fromConnection_(self, output, sample, connection):
            owner = self.owner()
            if owner is not None:
                owner.dropped += 1

    return GyroD1BU113Sink


class LiveCapture:
    """read() returns (sample PTS in seconds, monotonic receive time, gray uint8 HxW)."""

    def __init__(self):
        self._frames = queue.Queue(maxsize=QUEUE_SIZE)
        self._session = self._output = self._delegate = self._queue = None
        self._accepting = self._failed = False
        self._latest = None
        self.dropped = 0

    def __enter__(self):
        if "--live" not in sys.argv[1:]:
            raise _CaptureError("実機入力には --live が必要です。")
        if self._session is not None:
            raise _CaptureError("すでに映像を取得中です。")
        try:
            import AVFoundation as av
            import CoreMedia as cm
            import Quartz as cv
            import dispatch
            self._cm, self._cv = cm, cv
            _authorize(av)
            device = _select(av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeVideo))
            video, _ = av.AVCaptureDeviceInput.deviceInputWithDevice_error_(device, None)
            session = self._session = av.AVCaptureSession.alloc().init()
            if video is None or not session.canAddInput_(video):
                raise _CaptureError("BU113の映像を開けません。ほかの録画アプリを閉じてください。")
            session.addInput_(video)
            if session.canSetSessionPreset_(av.AVCaptureSessionPreset1920x1080):
                session.setSessionPreset_(av.AVCaptureSessionPreset1920x1080)
            output = self._output = av.AVCaptureVideoDataOutput.alloc().init()
            if not session.canAddOutput_(output):
                raise _CaptureError("BU113の映像出力を構成できません。")
            session.addOutput_(output)
            formats = output.availableVideoCVPixelFormatTypes()
            fmt = next((f for f in _formats(cv) if f in formats), None)
            if fmt is None:
                raise _CaptureError("BU113の映像形式に対応していません。")
            output.setVideoSettings_({cv.kCVPixelBufferPixelFormatTypeKey: fmt})
            output.setAlwaysDiscardsLateVideoFrames_(True)
            _prefer_60(device, output.connectionWithMediaType_(av.AVMediaTypeVideo), cm)
            self._queue = dispatch.dispatch_queue_create(b"gyro.d1.bu113", None)
            self._delegate = _delegate_class().alloc().init()
            self._delegate.owner = weakref.ref(self)
            self._accepting = True
            output.setSampleBufferDelegate_queue_(self._delegate, self._queue)
            session.startRunning()
            if not session.isRunning():
                raise _CaptureError("BU113を開始できません。USB接続とHDMI信号を確認してください。")
            return self
        except BaseException as exc:
            self.close()
            if isinstance(exc, _CaptureError) or not isinstance(exc, Exception):
                raise
            if isinstance(exc, ImportError):
                raise _CaptureError("PyObjCのAVFoundation・CoreMedia・Quartz・dispatchを確認してください。") from None
            raise _CaptureError("BU113の初期化に失敗しました。カメラ権限とUSB接続を確認してください。") from None

    def _sample(self, sample, received):
        if not self._accepting:
            return
        try:
            pts = self._cm.CMTimeGetSeconds(self._cm.CMSampleBufferGetPresentationTimeStamp(sample))
            if not math.isfinite(pts):
                raise ValueError
            frame = pts, received, _gray(self._cv, self._cm.CMSampleBufferGetImageBuffer(sample))
            self._latest = (pts, received)
        except Exception:
            self._accepting, self._failed, frame = False, True, None
        # Single serial producer. Keep recent samples and never block the card.
        try:
            self._frames.put_nowait(frame)
        except queue.Full:
            try:
                self._frames.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self._frames.put_nowait(frame)

    def trim_ready(self, frame, now, *, dropped_at_start=0):
        # BU113 on this Mac uses host PTS. Suppress output if the epoch,
        # latest sample age or decoder status cannot confirm a live feed.
        # Only the one-point trial may establish a baseline after a clean
        # warmup. Older tests retain their loss-free entire-session check.
        if (not self._accepting or self._failed or self._latest is None or
                type(dropped_at_start) is not int or dropped_at_start < 0 or
                self.dropped != dropped_at_start):
            return False
        pts, received = self._latest
        return frame <= received <= now <= received+.025 and 0 <= received-pts <= .025

    def read(self, timeout=2.0, *, latest=False):
        if not self._accepting and not self._failed:
            raise _CaptureError("映像取得が開始されていません。")
        if not self._failed:
            try:
                frame = self._frames.get(timeout=timeout)
            except queue.Empty:
                raise _CaptureError("BU113の映像が途切れました。USBとHDMI入力を確認してください。") from None
            if latest:
                # The picker only displays a preview. Do not run an old
                # backlog through imshow when the UI has been busy.
                for _ in range(QUEUE_SIZE):
                    if frame is None:
                        break
                    try:
                        frame = self._frames.get_nowait()
                    except queue.Empty:
                        break
            if frame is not None and not self._failed:
                return frame
        raise _CaptureError("BU113の映像または表示時刻を取得できません。")

    def close(self):
        self._accepting = False
        if self._output is not None and self._delegate is not None:
            try:
                self._output.setSampleBufferDelegate_queue_(None, None)
            except Exception:
                pass
        if self._session is not None:
            try:
                self._session.stopRunning()
            except Exception:
                pass
        self._session = self._output = self._delegate = self._queue = None
        self._frames = queue.Queue(maxsize=QUEUE_SIZE)
        self._failed = False

    def __exit__(self, *_):
        self.close()
