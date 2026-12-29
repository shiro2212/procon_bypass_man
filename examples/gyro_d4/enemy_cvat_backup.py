#!/usr/bin/env python3
"""Build an offline CVAT project backup v1.0 from a curated train-only tree.

Usage: python3 enemy_cvat_backup.py PROJECT_NAME RECORDINGS_DIR OUTPUT.zip
RECORDINGS_DIR/<recording_id>/<filename>.jpg, one task and one job per directory.
Use Projects > Restore from backup, not dataset or annotation import.
The CLI checks the neighbouring manifest.csv from enemy_mine.py before packing.
"""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

# CVAT cvat/apps/engine/backup.py, ProjectImporter and TaskImporter.
# The destination assigns database IDs. Exported labels have names only.
LABELS = [dict(name="enemy", type="rectangle", color="#ff6347", attributes=[], sublabels=[])]
BLANK = [dict(version=0, tags=[], shapes=[], tracks=[], intervals=[])]


def metadata(name):
    return dict(version="1.0", name=name, labels=LABELS, status="annotation", bug_tracker="")


def task_metadata(recording, images):
    last = len(images) - 1
    # CVAT derives job_file_mapping from relative file names in custom segments.
    job = dict(type="annotation", status="annotation", start_frame=0, stop_frame=last,
               files=[p.name for p in images])
    data = dict(chunk_type="imageset", storage="local", storage_method="cache",
                image_quality=100, chunk_size=min(len(images), 36),
                start_frame=0, stop_frame=last, sorting_method="lexicographical",
                deleted_frames=[], custom_segments=True)
    return dict(**metadata(recording), subset="train", jobs=[job], data=data)


def entries(folder):
    for entry in sorted(folder.iterdir()):
        if entry.name == ".DS_Store":
            continue
        if entry.is_symlink() or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", entry.name):
            raise ValueError(f"Unsafe input name or symlink: {entry}")
        yield entry


def inventory(source):
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Expected a directory: {source}")
    recordings = {}
    for folder in entries(source):
        if not folder.is_dir():
            raise ValueError(f"Expected a recording directory: {folder}")
        images = list(entries(folder))
        if not images:
            raise ValueError(f"No images in {folder}")
        for p in images:
            if not p.is_file() or p.suffix.lower() != ".jpg":
                raise ValueError(f"Expected a .jpg file: {p}")
        recordings[folder.name] = images
    if not recordings:
        raise ValueError(f"No recording directories in {source}")
    return recordings


def check_selection(recordings, manifest):
    # The archive must have the same images in the same order as the reviewed set.
    with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(r["recording"], int(r["task_frame"])): (r["filename"], r["sha256"])
                for r in rows}
    actual = {(name, i): (p.name, sha256(p.read_bytes()).hexdigest())
              for name, images in recordings.items() for i, p in enumerate(images)}
    if len(rows) != len(expected) or expected != actual:
        raise ValueError("Review manifest does not match the image folders")


def pack(project, source, destination, *, manifest=None, drafts=None):
    source, destination = Path(source), Path(destination)
    if not project.strip() or len(project) > 256:
        raise ValueError("Expected a project name of 1–256 characters")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if destination.suffix.lower() != ".zip" or source.resolve() in destination.resolve().parents:
        raise ValueError("Choose a .zip destination outside the input tree")
    recordings = inventory(source)
    if manifest is not None:
        check_selection(recordings, manifest)
    if drafts is not None:
        if manifest is None or set(drafts) != set(recordings):
            raise ValueError("Draft recording list mismatch")
    annotation_count = 0
    manifests = {"project.json": metadata(project)}
    files = {}
    for index, (recording, images) in enumerate(recordings.items()):
        prefix = f"task_{index}"
        manifests[f"{prefix}/task.json"] = task_metadata(recording, images)
        job = dict(BLANK[0])
        if drafts is not None:
            manifests[f"{prefix}/task.json"]["subset"] = "review"
            job["shapes"] = drafts[recording]
            annotation_count += len(job["shapes"])
        manifests[f"{prefix}/annotations.json"] = [job]
        for image in images:
            files[f"{prefix}/data/{image.name}"] = image

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as tmp:
        with ZipFile(tmp.name, "w") as archive:
            for key, manifest in manifests.items():
                archive.writestr(key, json.dumps(manifest, ensure_ascii=False))
            for key, image in files.items():
                jpeg = image.read_bytes()
                if not jpeg.startswith(b"\xff\xd8\xff") or not jpeg.endswith(b"\xff\xd9"):
                    raise ValueError(f"Bad JPEG markers: {image}")
                archive.writestr(key, jpeg)

        # Reading each member verifies its CRC. Compare to the source before publishing.
        with ZipFile(tmp.name) as archive:
            if archive.namelist() != list(manifests) + list(files):
                raise ValueError("Archive contents mismatch")
            for key, manifest in manifests.items():
                if json.loads(archive.read(key)) != manifest:
                    raise ValueError(f"Metadata mismatch: {key}")
            for key, image in files.items():
                if archive.read(key) != image.read_bytes():
                    raise ValueError(f"Image mismatch: {key}")

        # Publish only a complete archive and never replace a previous one.
        os.link(tmp.name, destination)
    return {"project": project, "tasks": len(recordings), "jobs": len(recordings),
            "images": len(files), "annotations": annotation_count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        summary = pack(args.project, args.source, args.output,
                       manifest=args.source.parent / "manifest.csv")
        print(json.dumps(summary, ensure_ascii=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
