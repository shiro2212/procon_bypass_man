"""Offline comparison of fixed v37 candidates with v34 validation stills only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

import cv2 as cv
import numpy as np

from enemy_purple_risk import other_days, report
from enemy_training_audit import checked, sources
from enemy_validation import read, require, unique, write


# E has no confirmed stage title. Do not label it as a different stage.
STAGES = dict(C="ナメロウ金属", D="ネギトロ炭鉱", E="未確定", F="タカアシ経済特区",
              G="マンタマリア号", H="チョウザメ造船", I="クサヤ温泉")
REPORTS = {"original": "16e14178751f76144ef63af886001dfb7e56ce8c87920707c0e355b587a09efe",
           "added": "1072ff197a3c4bb5174139ac8c1aec414ca2dbf7168a220a1de40115bd7e7831"}


def table(path, sha):
    checked(path, sha)
    return read(path)


def inputs(v24, v34, v37):
    base, mined, aliases = sources(v34 / "extension/manifest.csv")
    stages = table(v37 / "survey/stages.csv",
                   "ace9789ccfe4b7e5d233a5422c3e84428704cf8c85c36965efae659ae57a1b05")
    stages = {r["recording"]: r["stage"] for r in stages}
    require(len(stages) == 5 and set(stages).isdisjoint(set(base) | mined | set(aliases.values())),
            "Reused source IDs")
    rows = table(v37 / "material/items.csv",
                 "9a7e3073424c2385200850b9d184f55a681fe364c4f6f5079d1ca65be92a92f7")
    candidates, tests = [], []
    for r in rows:
        if r["kind"] != "confirmed":
            continue
        rec, name = r["recording"], r["filename"]
        require(rec in stages and re.fullmatch(r"\d{8}-\d{6}_\d{6}\.jpg", name)
                and name.startswith(rec+"_") and r["role"] == "same_day", "Invalid candidate")
        candidates.append(dict(name=name, recording=rec, stage=stages[rec], sha=r["sha256"],
                               bright_box=float(r["bright"]), anchor=r["anchor"], height=float(r["height"]), pts=float(r["pts"]),
                               within_cap=r["within_cap"] == "True", boxes=[json.loads(r["box"])],
                               path=v37 / "material/images" / name))
    for label, sha in REPORTS.items():
        report = json.loads(checked(v34 / label / "provenance.json", sha))
        original = label == "original"
        root = v34 if original else v34 / "extension"
        truth = table((v24 if original else root) / "truth.csv", report["inputs"]["truth.csv"])
        boxes = defaultdict(list)
        for r in truth:
            if r["status"] in ("enemy", "unclear"):
                boxes[r["window"][0], int(r["frame"])].append([int(r[k]) for k in ("x1", "y1", "x2", "y2")])
        for name, digest in sorted(report["images"].items()):
            alias = name[0]
            require(re.fullmatch(r"[C-I]/\d{5}\.png", name)
                    and alias in ("CDE" if original else "FGHI"), "Unexpected validation still")
            frame = int(name[2:7])
            tests.append(dict(name=name, recording=aliases[alias], stage=STAGES[alias], sha=digest,
                              alias=alias, frame=frame, boxes=boxes.pop((alias, frame), []),
                              path=root / "validation" / name))
        require(not boxes, "Unmatched reference")
    unique(candidates + tests, lambda r: r["name"])
    require(len(candidates) == 71 and len({c["anchor"] for c in candidates}) == 48
            and Counter(t["alias"] for t in tests) == dict.fromkeys(STAGES, 32), "Unexpected count")
    return candidates, tests


def patch(image):
    return cv.resize(image[135:922, 64:1856], (48, 24), interpolation=cv.INTER_AREA)


def area_mask(boxes):
    # Mask HUD, status text, reticle, own character, and all known/uncertain targets.
    area = np.zeros((540, 960), np.uint8)
    area[88:434, 32:928] = 255
    area[:140, 734:] = 0  # Score and special gauge, including its lower edge.
    area[390:, :120] = 0  # Directional prompts.
    area[284:, 335:625] = 0
    cv.circle(area, (480, 270), 48, 0, -1)
    for box in boxes:
        x, y, u, v = (round(t/2) for t in box)
        area[max(y-16, 0):v+16, max(x-16, 0):u+16] = 0
    return area


def describe(image, boxes):
    half = cv.resize(image, (960, 540), interpolation=cv.INTER_AREA)
    mask = area_mask(boxes)
    gray = cv.cvtColor(half, cv.COLOR_BGR2GRAY)
    keypoints, desc = cv.SIFT_create(nfeatures=900).detectAndCompute(gray, mask)
    # SIFT may return several orientations at the very same point.
    keep, occupied = [], set()
    for i in sorted(range(len(keypoints)), key=lambda j: -keypoints[j].response):
        cell = tuple(int(x//8) for x in keypoints[i].pt)
        if cell not in occupied:
            keep.append(i)
            occupied.add(cell)
            if len(keep) == 360:
                break
    points = np.float32([keypoints[i].pt for i in keep]).reshape(-1, 2)
    desc = desc[keep] if keep else np.empty((0, 128), np.float32)
    value = half.max(axis=2)[mask > 0]
    return points, desc, float(np.mean(value > 175)), float(np.mean(value < 75))


def prepare(row, folder):
    name = row["name"]
    data = checked(row["path"], row["sha"])
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    require(image is not None and image.shape == (1080, 1920, 3), "Unexpected image")
    thumb = patch(image)
    points, desc, bright, dark = describe(image, row["boxes"])
    preview = name.replace("/", "-").split(".")[0] + ".jpg"
    small = cv.resize(image, (640, 360), interpolation=cv.INTER_AREA)
    require(cv.imwrite(str(folder/preview), small, [cv.IMWRITE_JPEG_QUALITY, 91]), "Preview failed")
    return dict(**row, pixels=sha256(image).hexdigest(), thumb=thumb,
                points=points, desc=desc, bright=bright, dark=dark, pic="images/"+preview)


def cells(points):
    return len({(int(x//240), int(y//180)) for x, y in points})


def geometry(a, b):
    """Mutual ratio matching followed by partial affine agreement at half resolution."""
    if min(len(a["desc"]), len(b["desc"])) < 4:
        return 0, 0, []
    matcher = cv.BFMatcher(cv.NORM_L2)

    def good(src, dst):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(src, dst, k=2)
                if m.distance < .75*n.distance}

    forward = good(a["desc"], b["desc"])
    if len(forward) < 4:
        return 0, 0, []
    reverse = good(b["desc"], a["desc"])
    pairs = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if len(pairs) < 4:
        return 0, 0, []
    ia, ib = zip(*pairs)
    x, y = a["points"][list(ia)], b["points"][list(ib)]
    model, mask = cv.estimateAffinePartial2D(x, y, method=cv.RANSAC, ransacReprojThreshold=4)
    if model is None or mask.sum() < 4:
        return 0, 0, []
    keep = mask.ravel() != 0
    x, y = x[keep], y[keep]
    links = np.round(np.column_stack([x, y]).astype(float)*2/3, 2).tolist()
    return len(links), min(cells(x), cells(y)), links


def mae(a, b):
    return float(cv.norm(a["thumb"], b["thumb"], cv.NORM_L1)/a["thumb"].size)


def pair(a, b):
    n, spread, links = geometry(a, b)
    return dict(candidate=a["name"], recording=a["recording"], stage=a["stage"], height=a["height"],
                alias=b["alias"], test_stage=b["stage"], frame=b["frame"], score=mae(a, b),
                inliers=n, spread=spread, left=a["pic"], right=b["pic"], links=links,
                same_day=a["recording"][:8] == b["recording"][:8],
                stage_relation="unknown" if b["alias"] == "E" else
                "same" if b["stage"] == a["stage"] else "different",
                same_pixels=a["pixels"] == b["pixels"], background_gap=abs(a["bright"]-b["bright"]))


def strongest(r):
    return -r["inliers"], -r["spread"], r["score"], r["frame"]


def compare(a, tests):
    return [pair(a, b) for b in tests]


def run(v24, v34, v35, v36, v37, out):
    candidates, tests = inputs(v24, v34, v37)
    targets = table(v35 / "analysis/targets.csv",
                    "e1e27393a4db73619ddc779d645085afefa48275d72744f00677e3abc6116a1d")
    frames = table(v35 / "trace/index.csv",
                   "f2a261ebf61394bee4edbb38f512ec896a56cbd86394a62205dc9ad755f4bc1b")
    training = table(v36 / "analysis/recordings.csv",
                     "6aaba0af64c8a8143f1289bad66eb4d13bab1d72651c9620163dc2431a9a3fdf")
    survey = table(v37 / "survey/recordings.csv",
                   "d468814d8910b150029869649a399c29f1d12e8cfd5a5939a30e7b04082ddf1b")
    keyframes = table(v37 / "survey/keyframes.csv",
                      "e4030be23b3d28af0ac6d8bbef733bebad83f8ca7e8778e2c61f66d6dd4be12f")
    require(not out.exists(), "Use a new folder")
    folder = out / "images"
    folder.mkdir(parents=True)
    cv.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        images = list(pool.map(lambda r: prepare(r, folder), candidates + tests))
        a, b = images[:len(candidates)], images[len(candidates):]
        print("Verified images", len(a), len(b), flush=True)
        pairs = [r for batch in pool.map(lambda c: compare(c, b), a) for r in batch]
    require(len(pairs) == 15904, "Incomplete cross comparison")
    fields = ("name", "recording", "stage", "sha", "pixels", "bright", "dark", "pic", "anchor",
              "pts", "height", "within_cap", "bright_box", "alias", "frame")
    write(out / "images.csv", [{k: r.get(k, "") for k in fields} for r in images])
    write(out / "pairs.csv", [{k: v for k, v in r.items() if k != "links"} for r in pairs])
    groups = defaultdict(list)
    for p in pairs:
        groups[p["candidate"], p["alias"]].append(p)
    selected = []
    for rows in groups.values():
        require(len(rows) == 32, "Unexpected group")
        closest = min(rows, key=lambda r: r["score"])
        best = min(rows, key=strongest)
        selected.append(best)
        if closest != best:
            selected.append(closest)
    (out / "nearest.json").write_text(json.dumps(selected, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    require(template.count("__DATA__") == 1, "Invalid HTML template")
    payload = json.dumps(dict(pairs=selected), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (out / "review.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    within = []
    for label, items in (("candidate", a), ("validation", b)):
        for x, y in combinations(items, 2):
            within.append(dict(group=label, first=x["name"], second=y["name"], score=mae(x, y),
                               same_recording=x["recording"] == y["recording"],
                               same_pixels=x["pixels"] == y["pixels"]))
    write(out / "within.csv", within)
    report(out, a, b, pairs, within, targets, frames, training)
    write(out / "other_days.csv", list(other_days(survey, keyframes, tests, training)))
    best = min(pairs, key=strongest)
    print("Cross", len(pairs), "nearest", min(r["score"] for r in pairs),
          "strongest", best["candidate"], best["alias"], best["frame"], best["inliers"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v24", "v34", "v35", "v36", "v37", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
