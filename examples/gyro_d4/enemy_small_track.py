"""Track a v25 proposal in both time directions. Confirm labels with zoomed YOLO."""
from collections import Counter
from math import dist

import cv2 as cv
import numpy as np

from enemy_bridge import Bridge
from enemy_mine import evidence
from enemy_pseudo import digest, support, views
from enemy_review import require
from enemy_track import Detection, candidates, iou
from enemy_weak import _teams


def step(previous, image, before):
    """Reacquire with D4 in each direction. A failed cycle terminates this branch."""
    origin = Detection(before, None)
    forward = Bridge().advance(previous, image, before, origin.center)
    if forward is None:
        return None
    reverse = Bridge().advance(image, previous, forward, origin.center)
    if reverse is None or iou(before, reverse) < .80:
        return None
    if dist(origin.center, Detection(reverse, None).center) > .07*origin.height:
        return None
    return list(forward), iou(before, reverse)


def trace(read, seed, radius):
    """Use a fresh pairwise bridge on each edge, with no jumps over missing frames."""
    anchor = read(0)
    yield 0, anchor, seed, None
    for direction in (-1, 1):
        previous = anchor
        before = seed
        for n in range(1, radius+1):
            offset = n*direction
            image = read(offset)
            result = step(previous, image, before)
            if result is None:
                break
            before, cycle = result
            yield offset, image, before, cycle
            previous = image


def appearance(image, box):
    """Reject likely teammates, devices, HUD elements and patches without enemy ink."""
    teams = _teams(image)
    item = Detection(box, 1.)
    x, y = item.center
    w = box[2]-box[0]
    if (teams is None or not 155 < y < 840 or not .32*item.height <= w <= 1.5*item.height
            or (abs(x-960) < 215 and y >= 594)):
        return None
    check = evidence(image, item, teams)
    if (check["marker"] or check["device"] or check["enemy"] < .12
            or check["own"] >= check["enemy"]):
        return None
    return dict(enemy=check["enemy"], own=check["own"])


def measure(image, box, full, patch):
    """Only crops can confirm an enemy. Full frames can veto overlooked other enemies."""
    colors = appearance(image, box)
    if colors is None:
        return dict(reason="appearance")
    hits = views(image, [box], None, patch, widths=(320, 416, 512, 576, 640, 768, 896))
    info = dict(colors=colors, crops=[d for d in hits if d["score"] >= .15])
    proof = support(dict(boxes=[box], views=hits))
    if not proof:
        return dict(info, reason="crop")
    pair, = proof
    a, b = pair["normal"]["box"], pair["mirrored"]["box"]
    target = [(l+r)/2 for l, r in zip(a, b)]
    if (not 24 <= target[3]-target[1] < 75 or not box[3]-box[1] < 75
            or not max(a[3]-a[1], b[3]-b[1]) < 75 or iou(target, box) < .60):
        return dict(info, reason="size_or_overlap")
    if not appearance(image, target):
        return dict(info, reason="refined_appearance")
    screen = views(image, [], full, patch)
    info["screen"] = [d for d in screen if d["score"] >= .15]
    if any(iou(d["box"], target) < .25 for d in info["screen"] + info["crops"]):
        return dict(info, reason="other_candidate")
    return dict(info, reason="pair", pair=pair, target=target)


def investigate(row, frames, radius, full, patch, *, pivot=0, seed=None):
    def path(offset):
        index = int(row["frame"]) + pivot + offset
        return frames / f"{row['recording']}_{index:06d}.jpg"

    def read(offset):
        image = cv.imread(str(path(offset)))
        require(image is not None and image.shape == (1080, 1920, 3), "Bad track frame")
        return image

    start = seed if seed is not None else row["seed"]
    trail = []
    for offset, image, box, cycle in trace(read, start, radius):
        trail.append(dict(offset=offset+pivot, tracked=box, cycle=cycle, hash=digest(path(offset)),
                          **measure(image, box, full, patch)))
    return dict(anchor=row["filename"], seed=start, agreed=row["agreed"], pivot=pivot, trail=trail)


def nearby(row, frames, center, full, patch, pivots=(-7, 7, -3, 3, -10, 10)):
    """After a break, start a separate track. Never extrapolate through a gap."""
    reached = {p["offset"] for p in center["trail"]}
    for pivot in pivots:
        if pivot in reached:
            continue
        path = frames / f"{row['recording']}_{int(row['frame'])+pivot:06d}.jpg"
        image = cv.imread(str(path))
        require(image is not None and image.shape == (1080, 1920, 3), "Missing restart frame")
        hints = views(image, [row["seed"]], None, patch, widths=(416, 576, 768))
        plausible = [Detection(d["box"], d["score"]) for d in hints
                     if 24 <= d["box"][3]-d["box"][1] < 90 and d["box"][2]-d["box"][0] >= 16
                     and dist(Detection(row["seed"], None).center,
                              Detection(d["box"], None).center) <= 160]
        hits = candidates(plausible, .20)
        if len(hits) == 1 and appearance(image, hits[0].box):
            yield investigate(row, frames, min(4, 11-abs(pivot)), full, patch,
                              pivot=pivot, seed=hits[0].box)


def corroborated(track, strip):
    """A strong crop pair also needs a different frame on this unbroken D4 path."""
    photos = {p["offset"]: p for p in strip}
    points = {t["offset"]: t for t in track["trail"]}
    pivot = track["pivot"]
    require(points.keys() <= photos.keys() and pivot in points
            and len(points) == len(track["trail"]) == max(points)-min(points)+1,
            "Broken track")
    for offset, point in points.items():
        require(point["hash"] == photos[offset]["sha256"], "Wrong tracked frame")
        if offset != pivot:
            require(.80 <= point["cycle"] <= 1, "Failed reverse match")
    for offset, point in points.items():
        if point["reason"] != "pair":
            continue
        photo = photos[offset]
        nearby_hits = [(d["score"], other) for other, q in points.items()
                       if 1 <= abs(other-offset) <= 3
                       and photo["sha256"] != photos[other]["sha256"]
                       and q["reason"] not in ("appearance", "refined_appearance")
                       and abs(photo["pts"]-photos[other]["pts"]) <= .10
                       for d in q.get("crops", [])
                       if d["score"] >= .25 and iou(d["box"], q["tracked"]) >= .50]
        if not nearby_hits:
            continue
        score, other = max(nearby_hits)
        pair = point["pair"]
        quality = min(pair["normal"]["score"], pair["mirrored"]["score"])
        yield dict(filename=photo["filename"], sha256=photo["sha256"], boxes=[point["target"]],
                   evidence=[pair], anchor=track["anchor"], pivot=pivot, offset=offset, pts=photo["pts"],
                   witness=photos[other]["filename"], witness_score=score, quality=quality)


def diversify(pool, old, frames, batch, limit=30):
    """Rank without using validation. Cap correlated samples and remove near-duplicates."""
    def thumb(path, row):
        require(digest(path) == row["sha256"], "Selected pixels changed")
        image = cv.imread(str(path))
        return cv.resize(image[135:922, 64:1856], (48, 24), interpolation=cv.INTER_AREA)

    def key(name):
        recording, number = name[:-4].split("_")
        return recording, int(number)

    occupied = {key(r["filename"]) for r in old}
    hashes = {r["sha256"] for r in old}
    counts = Counter(r["filename"] for r in old if r["boxes"])
    chosen = []
    thumbs = [thumb(batch / "images" / key(r["filename"])[0] / r["filename"], r) for r in old]
    for r in sorted(pool, key=lambda r: (-r["quality"], -r["witness_score"], r["filename"])):
        name = r["filename"]
        recording, index = key(name)
        if (counts[r["anchor"]] >= 2 or r["sha256"] in hashes
                or any(s == recording and abs(i-index) < 5 for s, i in occupied)):
            continue
        candidate = thumb(frames / name, r)
        if any(np.mean(cv.absdiff(candidate, t)) < 9 for t in thumbs):
            continue
        thumbs.append(candidate)
        occupied.add((recording, index))
        hashes.add(r["sha256"])
        counts[r["anchor"]] += 1
        chosen.append(r)
        if len(chosen) >= limit:
            break
    return chosen
