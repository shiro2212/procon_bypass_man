"""Offline windows with synthetic candidates, timestamps and video."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d3"))
import scan
from rehearse import chart


def fixture(x,n):
    a = chart(x,-20)
    for i in range(n):
        a[:16,:16] = 9*i
        yield i/60,a


class ScanTest(unittest.TestCase):
    def test_static_duration_and_range(self):
        self.assertEqual(scan.inspect_window(fixture(40,10),60)["state"],"short")
        for x,state in ((40,"one"),(100,"two"),(-150,"outside")):
            self.assertEqual(scan.inspect_window(fixture(x,13),60)["state"],state)

    def test_no_retention_after_loss(self):
        import itertools
        self.assertEqual(scan.inspect_window(itertools.chain(
            fixture(40,13),[(13/60,chart(160,-20))]),60)["state"],"blocked")

    def test_file_only(self):
        with patch.object(scan.cv,"VideoCapture") as cap:
            with self.assertRaises(ValueError):
                scan.scan("0",0,1)
            cap.assert_not_called()

    def test_fixed_windows_after_early_stop(self):
        with TemporaryDirectory() as d:
            source = Path(d)/"chart.avi"
            # macOS OpenCV 4.6 can return zero PTS for FFV1 after seeking.
            # Use a timestamped MJPEG fixture and keep the real PTS checks.
            writer = cv.VideoWriter(str(source),cv.VideoWriter_fourcc(*"MJPG"),60.,(1920,1080))
            if not writer.isOpened():
                self.skipTest("No MJPG")
            try:
                held = chart(20,0)
                for i in range(24):
                    writer.write(held)
                for _,a in fixture(90,24):
                    writer.write(a)
                writer.write(held)
            finally:
                writer.release()
            rows = scan.scan(source,0,3)["rows"]
            self.assertEqual([(r["start"],r["state"]) for r in rows],[(0,"blocked"),(24,"two")])


if __name__=="__main__":
    cv.setNumThreads(2)
    unittest.main()
