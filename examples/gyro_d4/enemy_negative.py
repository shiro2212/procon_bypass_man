"""Mine hard negative examples exclusively from the v25 training pool."""
from collections import Counter

import cv2 as cv

from enemy_context import indexed, verify_strip
from enemy_pseudo import digest, load, teacher, views
from enemy_review import check_inputs, require
from enemy_track import candidates, iou


def empty_pool(batch, inventory, first, second):
    """An absent annotation alone never qualifies a frame as negative."""
    _, rows = check_inputs(batch, inventory)
    initial = indexed(load(first / "drafts.json"), rows)
    final = indexed(load(second / "compare/drafts.json"), rows)
    decisions = indexed(load(second / "decisions.json"), rows)
    strips = indexed(load(second / "index.json"), rows)
    frames = second / "frames"
    require(not frames.is_symlink(), "Linked context directory")
    pool = []
    for name, row in sorted(rows.items()):
        d = decisions[name]
        require(type(d["frame"]) is int and d["frame"] == int(row["task_frame"]),
                "Wrong v27 frame")
        if d["status"] != "empty" or d["boxes"] != []:
            continue
        if not all(r["hold"] is False and r["boxes"] == [] and r["uncertain"] == []
                   for r in (initial[name], final[name])):
            continue
        verify_strip(strips[name], row, frames)
        pool.append(row)
    return pool


def reactions(original, latest):
    """A false alarm in v29 with an overlapping baseline response."""
    hits = []
    before = candidates(original, .10)
    for d in candidates(latest, .15):
        found = [(iou(d.box, a.box), a.score) for a in before if iou(d.box, a.box) >= .65]
        if found:
            agreement, score = max(found)
            hits.append(dict(box=list(d.box), baseline=score, v29=d.score, agreement=agreement))
    return hits


def disputed(proposals):
    """Veto a possible missed enemy anywhere in the probed original or mirrored views."""
    good = [d for d in proposals if d["score"] >= .25]
    return any(a["flip"] != b["flip"] and max(a["score"], b["score"]) >= .40
               and iou(a["box"], b["box"]) >= .65 for a in good for b in good)


def choose(records, positives):
    """Limit the number from any one recording and keep complete empty frames."""
    require(positives and all(p["boxes"] for p in positives), "Missing positive labels")
    names = {r["filename"] for r in positives}
    hashes = {r["sha256"] for r in positives}
    groups = Counter()
    selected = []
    eligible = [r for r in records if r["hits"] and not r["disputed"]]
    for r in sorted(eligible, key=lambda r: (-max(d["v29"] for d in r["hits"]), r["filename"])):
        require(r["filename"] not in names and r["sha256"] not in hashes,
                "Repeated or conflicting image")
        names.add(r["filename"])
        hashes.add(r["sha256"])
        if groups[r["recording"]] < len(positives) and len(selected) < 2*len(positives):
            selected.append(dict(filename=r["filename"], sha256=r["sha256"], boxes=[],
                                 hits=r["hits"]))
            groups[r["recording"]] += 1
    require(len(selected) >= len(positives) and len(groups) >= 2,
            "Not enough distinct high-confidence negatives for this experiment")
    return selected


def mine(batch, inventory, first, second, weights, crop_weights, prior, positives, checkpoint_hash):
    """Read only the v29 training artifacts. Validation frames cannot enter mining."""
    plan = load(prior / "plan.json")
    result = load(prior / "result.json")
    require(digest(prior / "selected.json") == plan["selection"]
            and plan["baseline"] == digest(weights) and plan["crop"] == digest(crop_weights)
            and plan["checkpoint"] == checkpoint_hash, "Different v29 training sources")
    identity = lambda r: (r["filename"], r["sha256"], [list(b) for b in r["boxes"]])
    require([identity(r) for r in positives] == [identity(r) for r in load(prior / "selected.json")],
            "Changed positive pseudo-labels")
    pool = empty_pool(batch, inventory, first, second)
    frozen = load(inventory / "plan.json")
    original = teacher(weights, 640, frozen)
    latest = teacher(prior / "candidate.onnx", 640, {"weights": {"640": result["candidate"]}})
    patch = teacher(crop_weights, 320, frozen)
    records = []
    for row in pool:
        path = batch / "images" / row["recording"] / row["filename"]
        require(digest(path) == row["sha256"], "Changed negative image")
        image = cv.imread(str(path))
        require(image is not None and image.shape == (1080, 1920, 3), "Expected full HD")
        hits = reactions(original(image), latest(image))
        probes = views(image, [h["box"] for h in hits], original, patch) if hits else []
        records.append(dict(recording=row["recording"], filename=path.name, sha256=row["sha256"],
                            hits=hits, disputed=disputed(probes), probes=probes))
    return records, choose(records, positives)


def schedule(negatives, count, epochs, seed):
    """Cycle through hard negatives, alternating horizontal flip on successive uses."""
    import random
    order = list(negatives)
    require(len(order) >= count > 0, "Expected one distinct negative per positive each epoch")
    random.Random(seed).shuffle(order)
    return [[(order[i % len(order)], bool((i // len(order)) % 2))
             for i in range(epoch*count, (epoch+1)*count)] for epoch in range(epochs)]
