"""Check the offline CVAT project backup using only synthetic JPEGs."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
import enemy_cvat_backup as backup


class CvatBackupTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "images"
        self.source.mkdir()
        self.out = self.root / "backup.zip"

    def jpeg(self, recording, index):
        folder = self.source / recording
        folder.mkdir(exist_ok=True)
        path = folder / f"{recording}_{index:06d}.jpg"
        image = np.full((48, 64, 3), index % 256, dtype=np.uint8)
        self.assertTrue(cv.imwrite(str(path), image))
        return path

    def test_train_tasks_preserve_image_order_and_start_unannotated(self):
        # Intentionally create files and directories in reverse order.
        late = self.jpeg("20010202-123456", 72)
        second = self.jpeg("20010201-123456", 120)
        first = self.jpeg("20010201-123456", 24)
        (self.source / ".DS_Store").touch()
        (first.parent / ".DS_Store").touch()
        name = "敵検出 第25版"
        result = backup.pack(name, self.source, self.out)
        self.assertEqual(result, dict(project=name, tasks=2, jobs=2, images=3, annotations=0))
        with ZipFile(self.out) as z:
            self.assertIsNone(z.testzip())
            project = json.loads(z.read("project.json"))
            self.assertEqual(project["version"], "1.0")
            self.assertEqual(project["name"], name)
            label, = project["labels"]
            self.assertEqual((label["name"], label["type"]), ("enemy", "rectangle"))
            self.assertNotIn("id", label)
            expected = ["project.json"]
            for i, images in enumerate([[first, second], [late]]):
                prefix = f"task_{i}/"
                task = json.loads(z.read(prefix + "task.json"))
                self.assertEqual(task["name"], images[0].parent.name)
                self.assertEqual(task["labels"], project["labels"])
                self.assertEqual(task["subset"], "train")
                self.assertEqual(task["status"], "annotation")
                job, = task["jobs"]
                self.assertEqual(job["type"], "annotation")
                self.assertEqual(job["files"], [p.name for p in images])
                self.assertEqual(task["data"]["sorting_method"], "lexicographical")
                self.assertTrue(task["data"]["custom_segments"])
                for item in (task["data"], job):
                    self.assertEqual((item["start_frame"], item["stop_frame"]), (0, len(images)-1))
                annotations, = json.loads(z.read(prefix + "annotations.json"))
                self.assertEqual(annotations, dict(version=0, tags=[], shapes=[], tracks=[], intervals=[]))
                members = [prefix + "data/" + p.name for p in images]
                self.assertEqual([s for s in z.namelist() if s.startswith(prefix + "data/")], members)
                for key, image in zip(members, images):
                    self.assertEqual(z.read(key), image.read_bytes())
                expected.extend([prefix + "task.json", prefix + "annotations.json", *members])
            self.assertCountEqual(z.namelist(), expected)

    def test_preserve_existing_archive_and_dangling_symlink(self):
        self.jpeg("game", 0)
        backup.pack("original", self.source, self.out)
        previous = self.out.read_bytes()
        link = self.root / "link.zip"
        target = self.root / "missing.zip"
        link.symlink_to(target)
        for path in (self.out, link):
            with self.subTest(path=path), self.assertRaises(FileExistsError):
                backup.pack("replacement", self.source, path)
        self.assertEqual(self.out.read_bytes(), previous)
        self.assertTrue(link.is_symlink())
        self.assertFalse(target.exists())

    def test_reject_unreviewed_extra_frames_or_changed_content(self):
        original = self.jpeg("game", 0)
        manifest = self.root / "manifest.csv"
        manifest.write_text("recording,task_frame,filename,sha256\n"
                            f"game,0,{original.name},{sha256(original.read_bytes()).hexdigest()}\n")
        backup.check_selection(backup.inventory(self.source), manifest)
        extra = self.jpeg("game", 72)
        for changed in (False, True):
            if changed:
                original.write_bytes(extra.read_bytes())
                extra.unlink()
            with self.assertRaisesRegex(ValueError, "manifest"):
                backup.pack("test", self.source, self.out, manifest=manifest)
            self.assertFalse(self.out.exists())

    def test_reject_invalid_project_or_destination(self):
        image = self.jpeg("game", 0)
        for name, path in [("  ", self.out), ("x"*257, self.out),
                           ("test", self.root / "bad.txt"), ("test", image.parent / "nested.zip")]:
            with self.subTest(name=name, path=path), self.assertRaises(ValueError):
                backup.pack(name, self.source, path)
            self.assertFalse(path.exists())

    def test_reject_empty_inventory_or_empty_task(self):
        with self.assertRaises(ValueError):
            backup.pack("test", self.source, self.out)
        self.jpeg("game", 0)
        (self.source / "empty").mkdir()
        with self.assertRaises(ValueError):
            backup.pack("test", self.source, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_unsafe_names_links_and_unexpected_files(self):
        image = self.jpeg("game", 0)
        folder = image.parent
        for path in (folder / "bad name.jpg", folder / "labels.txt", self.source / "loose.jpg"):
            path.write_bytes(image.read_bytes())
            with self.subTest(path=path), self.assertRaises(ValueError):
                backup.pack("test", self.source, self.out)
            path.unlink()
        (folder / "copy.jpg").symlink_to(image)
        with self.assertRaises(ValueError):
            backup.pack("test", self.source, self.out)
        self.assertFalse(self.out.exists())

    def test_corrupt_jpeg_leaves_no_partial_archive(self):
        self.jpeg("game", 0)
        image = self.jpeg("game", 24)
        image.write_bytes(image.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "JPEG"):
            backup.pack("test", self.source, self.out)
        self.assertEqual(list(self.root.iterdir()), [self.source])


if __name__ == "__main__":
    unittest.main()
