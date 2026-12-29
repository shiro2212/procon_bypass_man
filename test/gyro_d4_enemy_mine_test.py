"""Offline v25 safeguards. Only synthetic inputs are used."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_mine as mine


def box(**values):
    base = dict(height=52, confidence=.12, view="full", own=.01, enemy=.2,
                device=False, marker=False, box=[330, 240, 360, 292])
    return {**base, **values}


class MiningTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "work"
        self.out = self.root / "out"
        self.rows = [dict(recording=f"2001010{i}-111111", bytes=str(i), role=role)
                     for i, role in enumerate(["validation"]*3 + ["reserved"]*3 + ["legacy"], 1)]
        self.plan = dict(validation={str(i): r["recording"]+".mp4"
                                     for i, r in enumerate(self.rows[:3])},
                         reserved=[r["recording"]+".mp4" for r in self.rows[3:6]])
        self.first = self.video("20010201-123456", 11)
        self.second = self.video("20010202-123456", 12)

    def video(self, stem, size):
        path = self.root / (stem + ".mp4")
        path.write_bytes(b"x" * size)
        return path

    def cli(self, videos):
        mine.write(self.root / "manifest.csv", self.rows)
        weights = self.root / "model"
        weights.write_bytes(b"test model")
        digest = sha256(weights.read_bytes()).hexdigest()
        self.plan["weights"] = {"640": digest, "320": digest}
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        args = ["enemy_mine.py", "--inventory", self.root, "--weights", weights,
                "--crop-weights", weights, "--work", self.work, "--out", self.out]
        for path in videos:
            args.extend(["--video", path])
        return list(map(str, args))

    def test_validate_all_sources_before_scanning(self):
        blocked = self.video(self.rows[5]["recording"], 19)
        with patch.object(sys, "argv", self.cli([self.first, blocked])), \
                patch.object(mine, "scan") as scan:
            with self.assertRaisesRegex(ValueError, "Ineligible"):
                mine.main()
            scan.assert_not_called()
        self.assertFalse(self.work.exists())
        self.assertFalse(self.out.exists())

    def test_protected_dates_copies_and_ambiguous_inputs(self):
        def validate(*videos):
            return mine.validate_sources(self.rows, self.plan, videos)
        self.assertEqual(validate(self.first, self.second),
                         [self.first.resolve(), self.second.resolve()])
        link = self.root / "20010307-000000.mp4"
        link.symlink_to(self.second)
        for bad in [self.video(r["recording"], 21) for r in self.rows] + [
                self.video("20010102-000000", 22), self.video("20010105-000000", 23),
                self.video("20010301-000000", 3), self.video("20010302-000000", 6),
                self.video("20010303-000000", 11), self.video("renamed", 24), self.first, link]:
            with self.subTest(bad=bad.name), self.assertRaises(ValueError):
                validate(self.first, bad)
        self.plan["reserved"][0] = self.first.name
        with self.assertRaises(ValueError):
            validate(self.second)

    def test_review_reasons_and_missing_detections(self):
        frame = dict(activity=900, enemy_area=.2)
        for reason, evidence in [
                ("small", box(height=74, view="crop")), ("weak", box(height=75)),
                ("body", box(height=90, confidence=.2)), ("ink", box(enemy=.55)),
                ("teammate", box(marker=True)), ("device", box(device=True)),
                ("own_color", box(own=.6))]:
            with self.subTest(reason=reason):
                result = mine.priority(dict(frame, boxes=[evidence]))
                self.assertEqual(result[1:], (reason, evidence))
        self.assertEqual(mine.priority(dict(frame, boxes=[]))[1:], ("search", None))
        self.assertIsNone(mine.priority(dict(frame, activity=0, boxes=[box(height=18)])))

    def test_separation_uses_presentation_times(self):
        selected = [dict(pts=0.), dict(pts=10.)]
        self.assertTrue(mine.separated(dict(pts=1.2), selected))
        self.assertFalse(mine.separated(dict(pts=1.19), selected))
        self.assertFalse(mine.separated(dict(pts=9.2), selected))

    def candidates(self, video, samples):
        folder = self.work / video.stem
        folder.mkdir(parents=True)
        frames = []
        for index, level, boxes in samples:
            name = f"{video.stem}_{index:06d}.jpg"
            image = np.full((1080, 1920, 3), level, dtype=np.uint8)
            self.assertTrue(cv.imwrite(str(folder / name), image))
            frames.append(dict(frame=index, filename=name, pts=index/60, crop_calls=0,
                               activity=900, enemy_area=.2, boxes=boxes))
        metadata = dict(recording=video.stem, bytes=video.stat().st_size,
                        step=24, sampled=150, frames=frames)
        path = folder / "candidates.json"
        path.write_text(json.dumps(metadata))
        return path, metadata

    def test_reject_invalid_cache_before_image_selection(self):
        path, data = self.candidates(self.first, [(0, 80, [box()])])
        frame, = data["frames"]
        for index, corrupt in enumerate([
                dict(recording=self.second.stem), dict(bytes=0), dict(step=0),
                dict(frames=[dict(frame, frame=-1, filename=f"{self.first.stem}_-00001.jpg")]),
                dict(frames=[dict(frame, frame=1, filename=f"{self.first.stem}_000001.jpg")]),
                dict(frames=[dict(frame, frame=3600, filename=f"{self.first.stem}_003600.jpg")]),
                dict(frames=[dict(frame, filename="../other.jpg")]),
                dict(frames=[dict(frame, pts=float("inf"))]), dict(frames=[frame, frame])]):
            path.write_text(json.dumps({**data, **corrupt}))
            with self.subTest(index=index), patch.object(mine, "choose") as choose:
                with self.assertRaises(ValueError):
                    mine.pack([self.first], self.work, self.root / str(index), 10)
                choose.assert_not_called()

    def test_cache_stride_and_links(self):
        self.candidates(self.first, [(0, 80, [box()])])
        folder = self.work / self.first.stem
        with self.assertRaisesRegex(ValueError, "stride"):
            mine.pack([self.first], self.work, self.root / "wrong", 1, expected_step=12)
        image, = folder.glob("*.jpg")
        real = image.rename(self.root / "actual.jpg")
        image.symlink_to(real)
        with self.assertRaisesRegex(ValueError, "identifier"):
            mine.pack([self.first], self.work, self.out, 1)

    def test_reuse_skip_near_duplicates_and_archive_order(self):
        # The highest-ranked frame is later than the earliest one. Frame 24
        # competes with frame 0, and 240 is nearly identical to 120.
        self.candidates(self.first, [(120, 90, [box(device=True)]),
                                     (24, 150, [box(confidence=.03)]),
                                     (0, 40, [box()]), (240, 94, [box()]),
                                     (360, 170, [box(marker=True)]), (480, 210, [])])
        self.candidates(self.second, [(0, 41, [box()]), (120, 140, [box()])])
        skip = self.root / "skip.txt"
        skip.write_text(f"{self.first.stem}_000360.jpg\n", encoding="utf-8-sig")
        argv = self.cli([self.first, self.second]) + ["--reuse", "--skip", str(skip)]
        with patch.object(sys, "argv", argv), patch.object(mine, "scan") as scan:
            mine.main()
            scan.assert_not_called()
        rows = mine.read(self.out / "manifest.csv")
        self.assertEqual([r["reason"] for r in rows], ["small", "device", "search", "small"])
        self.assertEqual([r["selected"] for r in mine.read(self.out / "sources.csv")], ["3", "1"])
        for video, indices in [(self.first, [0, 120, 480]), (self.second, [120])]:
            subset = [r for r in rows if r["recording"] == video.stem]
            names = [f"{video.stem}_{i:06d}.jpg" for i in indices]
            self.assertEqual([r["filename"] for r in subset], names)
            self.assertEqual([int(r["task_frame"]) for r in subset], list(range(len(indices))))
            with ZipFile(self.out / "archives" / (video.stem + ".zip")) as archive:
                self.assertEqual(archive.namelist(), names)
                for row in subset:
                    payload = archive.read(row["filename"])
                    self.assertEqual(sha256(payload).hexdigest(), row["sha256"])
                    for folder in [self.work, self.out / "images"]:
                        self.assertEqual(payload, (folder / video.stem / row["filename"]).read_bytes())

    def test_output_cannot_be_overwritten(self):
        self.out.mkdir()
        existing = self.out / "manifest.csv"
        existing.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            mine.pack([self.first], self.work, self.out, 1)
        self.assertEqual(existing.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
