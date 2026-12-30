"""Offline multi-scale enemy proposals in screen coordinates, with no tracking state."""
import argparse
from dataclasses import dataclass
from math import dist
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from enemy_device import signature
from enemy_grid import _colors
from enemy_marker import teammate
from enemy_pseudo import digest, load, teacher, views as centered_views
from enemy_track import Detection, iou
from enemy_weak import _teams


def tiles():
    """Overlap even the smallest crops by more than one small player's height."""
    for width, columns, tops in ((448, 6, (96, 432)), (640, 5, (128,)), (896, 3, (80,))):
        for y in tops:
            for j in range(columns):
                yield round(j*(1920-width)/(columns-1)), y, width


@dataclass(frozen=True)
class View:
    detection: Detection
    tile: tuple
    mirrored: bool


def scan(image, detector):
    for x, y, size in tiles():
        crop = image[y:y+size, x:x+size]
        resized = cv.resize(crop, (320, 320), interpolation=cv.INTER_LINEAR)
        for mirrored in (False, True):
            patch = cv.flip(resized, 1) if mirrored else resized
            blob = cv.dnn.blobFromImage(patch, 1./255, swapRB=True)
            output = detector.session.run(None, {detector.name: blob})[0][0]
            for left, top, right, bottom, score, label in output[output[:, 4] >= .025].tolist():
                if not (label == 0 and .025 <= score <= 1 and 2 < left < right < 318
                        and 2 < top < bottom < 318):
                    continue
                if mirrored:
                    left, right = 320-right, 320-left
                scale = size/320
                box = x+left*scale, y+top*scale, x+right*scale, y+bottom*scale
                if 18 <= box[3]-box[1] <= 150 and box[2]-box[0] >= 8:
                    yield View(Detection(box, score), (x, y, size), mirrored)


def valid(d):
    x, y, u, v = d.box
    return 0 <= x < u <= 1920 and 0 <= y < v <= 1080 and u-x >= 8 and v-y >= 14


def field(d):
    x, y, u, v = d.box
    a, b = d.center
    return (valid(d) and 142 <= y and v <= 855 and 20 <= d.height < 100
            and .29 <= (u-x)/d.height <= 1.45 and not (abs(a-960) < 205 and b > 620))


def same(a, b):
    return (iou(a.box, b.box) >= .32 or
            dist(a.center, b.center) <= .32*max(a.height, b.height))


def seeds(views, base):
    """Seek promising locations even when the full frame missed them completely."""
    items = [v.detection for v in views if v.detection.score >= .065]
    items.extend(d for d in base if d.score >= .04)
    found = []
    for d in sorted(items, key=lambda item: -item.score):
        if field(d) and not any(same(d, z) for z in found):
            found.append(d)
            if len(found) == 6:
                break
    return found


def centered(image, detector, locations):
    """Confirm peaks at different scales with the object away from tile boundaries."""
    for peak in locations:
        for row in centered_views(image, [peak.box], None, detector, widths=(320, 416, 512, 576, 768)):
            size = row["width"]
            x, y = peak.center
            tile = max(0, min(1920-size, round(x-size/2))), max(0, min(1080-size, round(y-size/2))), size
            det = Detection(tuple(row["box"]), row["score"])
            if valid(det) and iou(peak.box, det.box) >= .32:
                yield View(det, tile, row["flip"])


def group(views):
    """A repeated output from the same crop and direction cannot vote twice."""
    pool = sorted(views, key=lambda v: -v.detection.score)
    while pool:
        peak = pool[0].detection
        if peak.score < .10:
            break
        votes = {}
        remaining = []
        for view in pool:
            if iou(peak.box, view.detection.box) >= .48:
                votes.setdefault((view.tile, view.mirrored), view)
            else:
                remaining.append(view)
        pool = remaining
        yield list(votes.values())


def fuse(votes):
    """Aggregate across views, capping each size/direction at one contribution."""
    by_scale = {}
    for v in votes:
        by_scale.setdefault((v.tile[-1], v.mirrored), v.detection)
    boxes = [d.box for d in by_scale.values()]
    scores = [d.score for d in by_scale.values()]
    box = tuple(float(n) for n in np.average(boxes, axis=0, weights=scores))
    return Detection(box, max(scores))


def features(image, item, teams):
    if not teams or not valid(item):
        return None
    enemy, own, white, area, dark, bright = _colors(image, item, teams)
    return dict(enemy=enemy, own=own, white=white, area=area, dark=dark, bright=bright,
                marker=bool(teammate(image, item.box)), device=signature(image, item.box) is not None)


def reject_full(image, d, teams, views):
    if not valid(d):
        return "invalid"
    info = features(image, d, teams)
    if info and info["marker"]:
        return "teammate"
    if info and info["own"] > .25 and info["own"] > 2*info["enemy"]:
        return "own_ink"
    if info and info["device"]:
        return "device"
    if d.height < 75 and d.score < .25 and not any(
            v.detection.score >= .055 and iou(d.box, v.detection.box) >= .35 for v in views):
        return "no_crop_support"
    return None


def profile(image, item, votes, teams, original):
    peak = votes[0]
    flip = max((v.detection.score for v in votes if v.mirrored != peak.mirrored), default=0.)
    other = max((v.detection.score for v in votes if v.tile[-1] != peak.tile[-1]), default=0.)
    full = max((d.score for d in original if valid(d) and iou(d.box, item.box) >= .35), default=0.)
    return dict(flip=flip, other=other, full=full, votes=len(votes),
                colors=features(image, item, teams))


def accept_crop(d, info):
    c = info["colors"]
    if not field(d) or not 28 <= d.height < 82 or c is None or c["marker"] or c["device"]:
        return False
    if (c["enemy"] < .07 or c["own"] > max(.18, 1.25*c["enemy"])
            or c["white"] >= .14 or c["area"] > .085 or c["dark"] > .58 or c["bright"] > .90):
        return False
    if d.height < 40 and (c["enemy"] < .15 or c["own"] > .12 or c["bright"] < .05):
        return False
    if info["full"] == 0 and c["enemy"] < .12:
        return False
    return (info["flip"] >= .08 and info["other"] >= .08 and info["votes"] >= 5
            and max(info["flip"], info["other"]) >= .13)


def merge(image, original, views):
    teams = _teams(image)
    removed, added, checks, retained = [], [], [], []

    def priority(d):
        # Break close ties in favour of boxes also localized by the crop detector.
        agreement = max((iou(d.box, v.detection.box) for v in views
                         if valid(d) and v.detection.score >= .08), default=0.)
        return (d.score >= .15, d.score + .25*agreement)

    for d in sorted(original, key=priority, reverse=True):
        reason = reject_full(image, d, teams, views)
        if not reason and any(same(d, old) for old in retained):
            reason = "duplicate"
        if reason:
            removed.append(dict(box=d.box, score=d.score, reason=reason))
        else:
            retained.append(d)
    proposals = []
    for votes in group(views):
        item = fuse(votes)
        info = profile(image, item, votes, teams, original)
        accepted = accept_crop(item, info)
        detail = dict(box=item.box, score=item.score, **info)
        checks.append(dict(detail, passed=accepted,
                           evidence=[dict(tile=v.tile, mirrored=v.mirrored, score=v.detection.score,
                                          box=v.detection.box) for v in votes]))
        if not accepted or any(same(item, old) for old in proposals):
            continue
        overlaps = [old for old in retained if same(item, old)]
        if any(old.score >= min(item.score, .15) for old in overlaps):
            continue
        for old in overlaps:
            retained.remove(old)
            removed.append(dict(box=old.box, score=old.score, reason="replaced"))
        proposals.append(item)
        added.append(detail)
    return retained+proposals, dict(added=added, removed=removed, checks=checks)


class Zoom:
    """One image in, one list of screen-space detections out. No frame or recording IDs."""

    def __init__(self, detector):
        if detector.side != 320:
            raise ValueError("Expected a 320-pixel crop detector")
        self.detector = detector

    def __call__(self, image, original):
        if image.shape != (1080, 1920, 3) or image.dtype != np.uint8:
            raise ValueError("Expected a full HD BGR image")
        start = perf_counter()
        views = list(scan(image, self.detector))
        locations = seeds(views, original)
        extra = list(centered(image, self.detector, locations))
        detections, audit = merge(image, original, views+extra)
        audit.update(grid_candidates=len(views), centered_candidates=len(extra),
                     locations=[d.box for d in locations], extra_ms=(perf_counter()-start)*1000)
        return detections, audit


def run(inventory, previous, crop_weights, out):
    from enemy_zoom_score import evaluate

    cv.setNumThreads(1)
    crop = teacher(crop_weights, 320, load(inventory / "plan.json"))
    settings = dict(crop=digest(crop_weights), tiles=list(tiles()), seed_limit=6,
                    centered_widths=[320, 416, 512, 576, 768], mirrored=True,
                    source=digest(Path(__file__)))
    return evaluate(inventory, previous, out, Zoom(crop), settings=settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field_name in ("inventory", "previous", "crop-weights", "out"):
        parser.add_argument("--" + field_name, required=True, type=Path)
    for row in run(**vars(parser.parse_args())):
        if row["alias"] == "all":
            print(row)
