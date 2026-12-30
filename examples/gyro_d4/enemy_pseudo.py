"""Generate conservative enemy pseudo-label candidates on training-only recordings."""
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import onnxruntime as rt

from enemy_context import checked_boxes, indexed
from enemy_io import OnnxEnemy
from enemy_review import check_inputs, require
from enemy_track import iou


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def eligible(batch, inventory, first, second):
    _, rows = check_inputs(batch, inventory)
    initial = indexed(load(first / "drafts.json"), rows)
    final = indexed(load(second / "compare/drafts.json"), rows)
    decisions = indexed(load(second / "decisions.json"), rows)
    chosen = {}
    for name, row in rows.items():
        a, b, d = initial[name], final[name], decisions[name]
        boxes = checked_boxes(b["boxes"])
        require(d["status"] in ("positive", "hold", "empty")
                and b["hold"] is (d["status"] == "hold") and checked_boxes(d["boxes"]) == boxes
                and type(d["frame"]) is int and d["frame"] == int(row["task_frame"]),
                "Inconsistent v27 metadata")
        if (boxes and d["status"] == "positive" and a["hold"] is False
                and a["uncertain"] == b["uncertain"] == [] and checked_boxes(a["boxes"]) == boxes):
            chosen[name] = dict(row, boxes=boxes)
    return chosen


def teacher(path, side, plan):
    require(digest(path) == plan["weights"][str(side)], "Unexpected teacher hash")
    options = rt.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = OnnxEnemy(rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]),
                      secondary=(side == 320), proposals=True)
    require(model.side == side, "Wrong input size")
    return model


def views(image, boxes, full, patch, *, widths=(320, 576, 896)):
    """Detect in the whole frame and label-centered patches, including mirrored inputs."""
    regions = [(0, 0, 1920, 1080)] if full is not None else []
    for x, y, u, v in boxes:
        for w in widths:
            left = max(0, min(1920 - w, round((x + u - w)/2)))
            top = max(0, min(1080 - w, round((y + v - w)/2)))
            if left + 8 <= x and u <= left + w - 8 and top + 8 <= y and v <= top + w - 8:
                regions.append((left, top, w, w))
    output = []
    for left, top, w, h in sorted(set(regions)):
        for mirrored in (False, True):
            crop = image[top:top+h, left:left+w]
            if mirrored:
                crop = cv.flip(crop, 1)
            if w == 1920:
                predictions = [(d.box, d.score) for d in full(crop)]
            else:
                tensor = cv.dnn.blobFromImage(crop, 1./255, (320, 320), swapRB=True)
                out = patch.session.run(None, {patch.name: tensor})[0][0]
                predictions = [((a*w/320, b*w/320, c*w/320, d*w/320), score)
                               for a, b, c, d, score, cls in out.tolist()
                               if cls == 0 and score >= .025 and 0 < a < c < 320 and 0 < b < d < 320]
            for (a, b, c, d), score in predictions:
                if mirrored:
                    a, c = w-c, w-a
                box = [left+a, top+b, left+c, top+d]
                if 0 <= box[0] < box[2] <= 1920 and 0 <= box[1] < box[3] <= 1080 and .025 <= score <= 1:
                    output.append(dict(width=w, flip=mirrored, box=box, score=score))
    return output


def assess(batch, inventory, first, second, weights, crop_weights):
    chosen = eligible(batch, inventory, first, second)
    plan = load(inventory / "plan.json")
    full, patch = teacher(weights, 640, plan), teacher(crop_weights, 320, plan)
    audit = []
    for name, row in sorted(chosen.items()):
        path = batch / "images" / row["recording"] / name
        require(digest(path) == row["sha256"], "Image changed")
        image = cv.imread(str(path))
        require(image is not None and image.shape == (1080, 1920, 3), "Expected full HD")
        evidence = views(image, row["boxes"], full, patch)
        audit.append(dict(filename=name, sha256=row["sha256"], boxes=row["boxes"], views=evidence))
    return audit

def support(row):
    """Every box must be supported. Dropping one box would create a false negative."""
    boxes = row["boxes"]
    if not boxes:
        return None
    if any(d["score"] >= .25 and max(iou(b, d["box"]) for b in boxes) < .25 for d in row["views"]):
        return None
    evidence = []
    for box in boxes:
        pairs = []
        valid = [d for d in row["views"] if d["score"] >= .25 and iou(box, d["box"]) >= .5
                 and sum(iou(b, d["box"]) >= .5 for b in boxes) == 1]
        for a in valid:
            for b in valid:
                if a["flip"] or not b["flip"] or max(a["score"], b["score"]) < .40:
                    continue
                agreement = iou(a["box"], b["box"])
                if agreement >= .65:
                    pairs.append(dict(normal=a, mirrored=b, agreement=agreement))
        if not pairs:
            return None
        evidence.append(max(pairs, key=lambda d: d["normal"]["score"] + d["mirrored"]["score"]))
    return evidence


def select(audit):
    selected = []
    for r in audit:
        matches = support(r)
        if matches:
            selected.append(dict(filename=r["filename"], sha256=r["sha256"], boxes=r["boxes"],
                                 evidence=matches))
    require(selected, "No high-confidence pseudo-labels")
    return selected
