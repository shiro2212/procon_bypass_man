"""Offline checks for the CVAT review draft. Only synthetic frames are used."""
import csv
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
import enemy_review as review


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class RectangleTest(unittest.TestCase):
    def test_allow_frame_boundary_and_subpixel_coordinates(self):
        for points in ([0, 0, 1920, 1080], [12.5, 25.25, 13, 26], [1919, 1079, 1920, 1080]):
            self.assertEqual(review.rectangle(points), tuple(points))

    def test_reject_invalid_coordinates(self):
        for points in (None, (1, 2, 3, 4), [1, 2, 3], [1, 2, 3, 4, 5],
                       [False, 0, 1, 1], [0, 0, "1", 1], [0, 0, 1, float("inf")],
                       [0, float("nan"), 1, 1], [-1, 0, 1, 1], [0, -1, 1, 1],
                       [0, 0, 1921, 1], [0, 0, 1, 1081], [0, 0, 0, 1],
                       [0, 0, 1, 0], [2, 0, 1, 1], [0, 2, 1, 1]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                review.rectangle(points)


class ReviewDraftTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.batch, self.inventory = root / "batch", root / "inventory"
        self.draft, self.out = root / "draft.json", root / "review.zip"
        self.inventory.mkdir()
        self.ledger = [dict(recording=f"2001010{i}-111111", role=role)
                       for i, role in enumerate(["validation"]*3 + ["reserved"]*3 + ["yolo"], 1)]
        self.plan = dict(validation={str(i): "dir/" + r["recording"] + ".mp4"
                                     for i, r in enumerate(self.ledger[:3])},
                         reserved=[r["recording"] + ".mp4" for r in self.ledger[3:6]])
        self.save_inventory()
        self.a, self.b = "20010201-123456", "20010202-123456"
        self.images = []
        self.rows = []
        for i, (name, index, frame) in enumerate([(self.a, 0, 24), (self.a, 1, 168),
                                                 (self.b, 0, 96), (self.b, 1, 192)]):
            path = self.batch / "images" / name / f"{name}_{frame:06d}.jpg"
            path.parent.mkdir(exist_ok=True, parents=True)
            self.assertTrue(cv.imwrite(str(path), np.full((1080, 1920, 3), i * 40, np.uint8)))
            self.images.append(path)
            self.rows.append(dict(recording=name, task_frame=index, filename=path.name,
                                  sha256=sha256(path.read_bytes()).hexdigest()))
        write_csv(self.batch / "manifest.csv", self.rows)
        self.frames = [dict(filename=r["filename"], sha256=r["sha256"],
                            boxes=[], uncertain=[], hold=False) for r in self.rows]

    def save_inventory(self):
        write_csv(self.inventory / "manifest.csv", self.ledger)
        (self.inventory / "plan.json").write_text(json.dumps(self.plan))

    def build(self, frames):
        self.draft.write_text(json.dumps(frames))
        return review.make_draft(self.batch, self.inventory, self.draft, self.out, "Review")

    def test_validate_order_and_image_identities(self):
        folders, by_name = review.check_inputs(self.batch, self.inventory)
        self.assertEqual(folders, {self.a: self.images[:2], self.b: self.images[2:]})
        for image, row in zip(self.images, self.rows):
            self.assertEqual(by_name[image.name]["sha256"], row["sha256"])

    def test_block_six_holdouts_their_dates_and_prior_sources(self):
        for row in self.ledger:
            names = [row["recording"]]
            if row["role"] != "yolo":
                names.append(row["recording"][:8] + "-222222")
            for name in names:
                # Keep all hashes, task order and folder names internally consistent.
                folder = self.batch / "images" / name
                folder.mkdir()
                image = folder / (name + "_000024.jpg")
                self.assertTrue(cv.imwrite(str(image), np.full((1080, 1920, 3), 195, np.uint8)))
                extra = dict(recording=name, task_frame=0, filename=image.name,
                             sha256=sha256(image.read_bytes()).hexdigest())
                write_csv(self.batch / "manifest.csv", self.rows + [extra])
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "eligible"):
                    review.check_inputs(self.batch, self.inventory)
                image.unlink()
                folder.rmdir()

    def test_mismatched_plan_and_overlapping_holdouts(self):
        self.plan["reserved"][0] = self.ledger[0]["recording"] + ".mp4"
        self.save_inventory()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            review.check_inputs(self.batch, self.inventory)
        self.ledger[3]["recording"] = self.ledger[0]["recording"]
        self.save_inventory()
        with self.assertRaisesRegex(ValueError, "distinct"):
            review.check_inputs(self.batch, self.inventory)

    def test_wrong_recording_prefix(self):
        self.images[0].rename(self.images[0].with_name(self.b + "_000024.jpg"))
        with self.assertRaisesRegex(ValueError, "Wrong recording"):
            review.check_inputs(self.batch, self.inventory)

    def test_changed_and_repeated_image(self):
        self.images[3].write_bytes(self.images[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "manifest"):
            review.check_inputs(self.batch, self.inventory)
        self.rows[3]["sha256"] = self.rows[0]["sha256"]
        write_csv(self.batch / "manifest.csv", self.rows)
        with self.assertRaisesRegex(ValueError, "Repeated image"):
            review.check_inputs(self.batch, self.inventory)

    def test_draft_coverage_and_fingerprints(self):
        first = self.frames[0]
        for supplied in ({}, self.frames[:-1], self.frames + [first],
                         self.frames[:-1] + [dict(first, filename="extra.jpg")],
                         [dict(first, sha256="a"*64)] + self.frames[1:]):
            with self.subTest(count=len(supplied)), self.assertRaises(ValueError):
                self.build(supplied)
            self.assertFalse(self.out.exists())

    def test_invalid_flags_boxes_and_hints(self):
        for change in (dict(hold=1), dict(uncertain=None), dict(boxes={}),
                       dict(boxes=[[0, 0, 0, 1]]), dict(uncertain=[[1, 2, 3, 1081]]),
                       dict(boxes=[[0, 0, 2, 2], [0., 0., 2., 2.]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.build(self.frames[:-1] + [dict(self.frames[-1], **change)])
            self.assertFalse(self.out.exists())

    def test_only_draft_boxes_are_exported_with_per_task_indices(self):
        hint = [120, 220, 132, 269]
        pair = [[0, 0, 32, 60], [91.5, 5, 112, 47]]
        last = [1800, 900, 1920, 1080]
        self.frames[0].update(uncertain=[hint])
        self.frames[1].update(boxes=pair, uncertain=[hint], hold=True)
        self.frames[2].update(boxes=[last])
        self.frames[3].update(hold=True)
        report = self.build(list(reversed(self.frames)))
        self.assertEqual(report, dict(project="Review", tasks=2, jobs=2, images=4,
                                      annotations=3, flagged_images=3))
        with ZipFile(self.out) as archive:
            self.assertIsNone(archive.testzip())
            for i, (name, frame, points) in enumerate([(self.a, 1, pair), (self.b, 0, [last])]):
                task = json.loads(archive.read(f"task_{i}/task.json"))
                self.assertEqual((task["name"], task["subset"]), (name, "review"))
                self.assertEqual(task["jobs"][0]["files"],
                                 [p.name for p in self.images[2*i:2*i+2]])
                job, = json.loads(archive.read(f"task_{i}/annotations.json"))
                self.assertEqual([s["points"] for s in job["shapes"]], points)
                for shape in job["shapes"]:
                    self.assertEqual((shape["frame"], shape["label"], shape["type"], shape["source"]),
                                     (frame, "enemy", "rectangle", "auto"))
                self.assertFalse(job["tracks"] or job["tags"] or job["intervals"])

    def test_never_overwrite_existing_output(self):
        self.out.write_bytes(b"existing review")
        with self.assertRaises(FileExistsError):
            self.build(self.frames)
        self.assertEqual(self.out.read_bytes(), b"existing review")

    def completed_fixture(self, transform=None):
        # Use a synthetic backup only. No real job state is changed.
        self.frames[1]["boxes"] = [[480, 270, 1440, 810]]
        self.frames[2]["boxes"] = [[40, 100, 60, 140]]
        self.build(self.frames)
        ready = self.out.with_name("ready.zip")
        with ZipFile(self.out) as src, ZipFile(ready, "w") as dest:
            for name in src.namelist():
                data = src.read(name)
                if name.endswith(".json"):
                    value = json.loads(data)
                    if name.endswith("task.json"):
                        value["jobs"][0]["status"] = "completed"
                    if transform:
                        transform(name, value)
                    data = json.dumps(value).encode()
                dest.writestr(name, data)
        return ready

    def test_stage_excludes_deleted_and_separates_true_negatives(self):
        def exclude(name, obj):
            if name == "task_1/task.json":
                obj["data"]["deleted_frames"] = [0]
        ready = self.completed_fixture(exclude)
        target = self.batch.parent / "addition"
        report = review.stage(self.batch, self.inventory, ready, target, confirmed=True)
        self.assertEqual(report, dict(images=3, excluded=1, empty=2, boxes=1))
        labels = target / "labels/train"
        for i, image in enumerate(self.images):
            written = target / "images/train" / image.name
            label = labels / (image.stem + ".txt")
            if i == 2:
                self.assertFalse(label.exists() or written.exists())
            else:
                self.assertEqual(written.read_bytes(), image.read_bytes())
                tokens = list(map(float, label.read_text().split()))
                self.assertEqual(tokens, [0, .5, .5, .5, .5] if i == 1 else [])
        self.assertFalse((target / "images/val").exists())
        with self.assertRaisesRegex(ValueError, "new output"):
            review.stage(self.batch, self.inventory, ready, target, confirmed=True)

    def test_hold_log_must_agree_with_completed_cvat_before_any_output(self):
        def exclude(name, obj):
            if name == "task_1/task.json":
                obj["data"]["deleted_frames"] = [0]
        ready = self.completed_fixture(exclude)
        target = self.batch.parent / "addition"
        empty, positive, removed, _ = [p.name for p in self.images]
        for mismatch in [{}, {empty: "positive"}, {positive: "exclude"}, {removed: "empty"},
                         {positive: "empty"}, {empty: "pending"}, {"extra.jpg": "exclude"}]:
            with self.subTest(outcomes=mismatch), self.assertRaises(ValueError):
                review.stage(self.batch, self.inventory, ready, target,
                             confirmed=True, outcomes=mismatch)
            self.assertFalse(target.exists())
        outcomes = {empty: "empty", positive: "positive", removed: "exclude"}
        report = review.stage(self.batch, self.inventory, ready, target, confirmed=True,
                              outcomes=outcomes)
        self.assertEqual(report, dict(images=3, excluded=1, empty=2, boxes=1))

    def test_refuse_incomplete_jobs_or_missing_review_confirmation(self):
        ready = self.completed_fixture()
        target = self.batch.parent / "addition"
        with self.assertRaisesRegex(ValueError, "Confirm"):
            review.stage(self.batch, self.inventory, ready, target)
        with self.assertRaisesRegex(ValueError, "completed"):
            review.stage(self.batch, self.inventory, self.out, target, confirmed=True)
        self.assertFalse(target.exists())

    def test_stage_checks_every_task_before_writing(self):
        def invalidate(name, obj):
            if name == "task_1/task.json":
                obj["jobs"][0]["files"].reverse()
        ready = self.completed_fixture(invalidate)
        target = self.batch.parent / "addition"
        with self.assertRaisesRegex(ValueError, "order"):
            review.stage(self.batch, self.inventory, ready, target, confirmed=True)
        self.assertFalse(target.exists())

    def test_reject_wrong_class_rotation_and_duplicates(self):
        def invalidate(name, obj):
            if name == "task_1/annotations.json":
                shape = obj[0]["shapes"][0]
                if change == "duplicate":
                    obj[0]["shapes"].append(shape)
                else:
                    shape.update(change)
        for change in [dict(label="other"), dict(rotation=1), dict(frame=-1), "duplicate"]:
            with self.subTest(change=change):
                ready = self.completed_fixture(invalidate)
                target = self.batch.parent / "addition"
                with self.assertRaises(ValueError):
                    review.stage(self.batch, self.inventory, ready, target, confirmed=True)
                self.assertFalse(target.exists())
                self.out.unlink()


if __name__ == "__main__":
    unittest.main()
