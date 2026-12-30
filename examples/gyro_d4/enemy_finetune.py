"""Train one isolated CPU-only YOLO26 enemy head on agreed pseudo-labels only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from enemy_negative import mine, schedule
from enemy_pseudo import assess, digest, select
from enemy_review import require, yolo

SEED = 29
WIDTHS = (1920, 1440, 1152, 1920, 1440, 1152)
BATCH = 3
LR = .00015


def view(image, boxes, width, flip, rng):
    """Random offset within a 16:9 field retaining every box. Match inference letterboxing."""
    height = width * 9 // 16
    left = max(0, int(np.ceil(max(b[2] for b in boxes) - width)))
    top = max(0, int(np.ceil(max(b[3] for b in boxes) - height)))
    right = min(1920-width, int(min(b[0] for b in boxes)))
    bottom = min(1080-height, int(min(b[1] for b in boxes)))
    if left > right or top > bottom:
        return view(image, boxes, 1920, flip, rng)
    x, y = rng.randint(left, right), rng.randint(top, bottom)
    frame = cv.resize(image[y:y+height, x:x+width], (640, 360), interpolation=cv.INTER_LINEAR)
    if flip:
        frame = cv.flip(frame, 1)
    frame = cv.copyMakeBorder(frame, 140, 140, 0, 0, cv.BORDER_CONSTANT, value=(114, 114, 114))
    targets = []
    for a, b, c, d in boxes:
        u = ((a + c)/2 - x)/width
        v = ((b + d)/2 - y)/width + 140/640
        targets.append((1-u if flip else u, v, (c-a)/width, (d-b)/width))
    return frame, targets


def minibatch(batch, rows, epoch, rng, negatives=()):
    import torch

    images, indices, labels = [], [], []
    for i, r in enumerate(rows):
        path = batch / "images" / Path(r["filename"]).stem.split("_")[0] / r["filename"]
        require(digest(path) == r["sha256"], "Training frame changed")
        image, boxes = view(cv.imread(str(path)), r["boxes"], WIDTHS[epoch], epoch%2 == 1, rng)
        images.append(image)
        indices.extend([i] * len(boxes))
        labels.extend(boxes)
    # Keep positive row indices and their augmentation RNG identical to v29.
    # Full frames retain the false alarm. Never turn a mined box into a target.
    for r, flip in negatives:
        require(r["boxes"] == [] and r["hits"], "Expected a mined negative")
        path = batch / "images" / Path(r["filename"]).stem.split("_")[0] / r["filename"]
        require(digest(path) == r["sha256"], "Negative frame changed")
        frame = cv.resize(cv.imread(str(path)), (640, 360), interpolation=cv.INTER_LINEAR)
        if flip:
            frame = cv.flip(frame, 1)
        images.append(cv.copyMakeBorder(frame, 140, 140, 0, 0, cv.BORDER_CONSTANT,
                                        value=(114, 114, 114)))
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)[:, [2, 1, 0]].contiguous()
    return dict(img=x.float()/255, batch_idx=torch.tensor(indices), cls=torch.zeros(len(indices), 1),
                bboxes=torch.tensor(labels, dtype=torch.float32))


def graph(path):
    import onnx
    return sha256(onnx.load(str(path)).graph.SerializeToString()).hexdigest()


def export(checkpoint):
    from ultralytics import YOLO
    return Path(YOLO(str(checkpoint)).export(format="onnx", imgsz=640, opset=17, batch=1,
                                             simplify=True, device="cpu", dynamic=False))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def chunks(rows, count):
    """Evenly distribute all rows, including a non-divisible final group."""
    return [rows[i*len(rows)//count:(i+1)*len(rows)//count] for i in range(count)]


def train_head(checkpoint, batch, selected, out, negatives=(), *,
               epochs=len(WIDTHS), negatives_per_epoch=None):
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg

    rng = random.Random(SEED)
    require(1 <= epochs <= len(WIDTHS) and selected, "Invalid training plan")
    count = len(selected) if negatives_per_epoch is None else negatives_per_epoch
    visits = schedule(negatives, count, epochs, SEED) if negatives else None
    steps = (len(selected)+BATCH-1)//BATCH
    require(not visits or steps <= count <= BATCH*steps, "Expected 1 to 3 negatives per step")
    if visits:
        save_json(out / "visits.json", [[dict(filename=r["filename"], flip=f) for r, f in epoch]
                                        for epoch in visits])
    torch.manual_seed(SEED)
    wrapper = YOLO(str(checkpoint))
    model = wrapper.model.float().cpu()
    require(model.end2end and model.names == {0: "enemy"}, "Expected end-to-end enemy detector")
    model.requires_grad_(False)
    head = model.model[-1]
    head.requires_grad_(True)
    if hasattr(head, "dfl"):
        head.dfl.requires_grad_(False)
    model.train()
    # No changes to the running statistics of the base network on a narrow sample.
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eval()
            layer.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    original = [p.detach().clone() for p in params]
    model.args = get_cfg(overrides=dict(epochs=epochs, imgsz=640, batch=BATCH*(2 if negatives else 1),
                                       device="cpu",
                                       seed=SEED, lr0=LR, optimizer="AdamW", amp=False))
    criterion = model.init_criterion()
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.0005)
    log = []
    for epoch in range(epochs):
        rows = rng.sample(selected, len(selected))
        losses = []
        extras = chunks(visits[epoch], steps) if visits else [()] * steps
        for group, extra in zip(chunks(rows, steps), extras):
            data = minibatch(batch, group, epoch, rng, extra)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = criterion(model(data["img"]), data)
            objective = loss.sum()/len(data["img"])
            require(torch.isfinite(objective).item(), "Nonfinite training loss")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params, 10., error_if_nonfinite=True)
            optimizer.step()
            losses.append(objective.item())
        criterion.update()
        log.append(dict(epoch=epoch+1, steps=len(losses), mean_loss=float(np.mean(losses))))
        print(log[-1], flush=True)
    change = max(float((p.detach() - old).abs().max()) for p, old in zip(params, original))
    require(0 < change < float("inf"), "No valid parameter update")
    model.eval()
    # Do not retain training metrics from the parent run in the new checkpoint.
    wrapper.ckpt = {"epoch": -1, "train_args": dict(vars(model.args)), "ema": None}
    wrapper.save(str(out / "candidate.pt"))
    return dict(epochs=log, trainable=sum(p.numel() for p in params), max_change=change)


def run(batch, inventory, first, second, weights, crop_weights, checkpoint, out, prior=None):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    import ultralytics

    require(not out.exists() and not out.is_symlink(), "Choose a new experiment directory")
    require(checkpoint.is_file() and checkpoint.suffix == ".pt", "Use a local checkpoint")
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    base = digest(checkpoint)
    audit = assess(batch, inventory, first, second, weights, crop_weights)
    selected = select(audit)
    print("Eligible and selected:", len(audit), len(selected), flush=True)
    negatives = []
    if prior is not None:
        review, negatives = mine(batch, inventory, first, second, weights, crop_weights,
                                 prior, selected, base)
        print("Empty and selected:", len(review), len(negatives), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        work = Path(work)
        copy = work / "source.pt"
        copy.write_bytes(checkpoint.read_bytes())
        require(digest(copy) == base and graph(export(copy)) == graph(weights),
                "Checkpoint export differs from v24 detector")
        target = work / "run"
        target.mkdir()
        save_json(target / "audit.json", audit)
        save_json(target / "selected.json", selected)
        labels = target / "labels"
        labels.mkdir()
        for r in selected + negatives:
            name = Path(r["filename"]).with_suffix(".txt")
            (labels / name).write_text("".join(yolo(b) for b in r["boxes"]), encoding="ascii")
        plan = dict(seed=SEED, epochs=len(WIDTHS), widths=WIDTHS, batch=BATCH, imgsz=640,
                    optimizer="AdamW", lr=LR, weight_decay=.0005, train="head only, BN frozen",
                    torch=torch.__version__, ultralytics=ultralytics.__version__, checkpoint=base,
                    baseline=digest(weights), crop=digest(crop_weights),
                    selection=digest(target / "selected.json"))
        if negatives:
            save_json(target / "negative-audit.json", review)
            save_json(target / "negatives.json", negatives)
            plan.update(batch=2*BATCH, positive_batch=BATCH, negative_batch=BATCH,
                        negative_selection=digest(target / "negatives.json"),
                        previous=digest(prior / "candidate.onnx"))
        save_json(target / "plan.json", plan)
        result = train_head(copy, batch, selected, target, negatives)
        pt = target / "candidate.pt"
        candidate = export(pt)
        require(graph(candidate) != graph(weights) and digest(checkpoint) == base
                and digest(weights) == plan["baseline"], "Check original and new weights")
        result.update(candidate=digest(candidate), pt=digest(pt), eligible=len(audit),
                      images=len(selected), boxes=sum(len(r["boxes"]) for r in selected))
        if negatives:
            result.update(images=len(selected) + len(negatives), positives=len(selected),
                          negatives=len(negatives), empty_pool=len(review),
                          reacted=sum(bool(r["hits"]) for r in review),
                          disputed=sum(r["disputed"] for r in review))
        save_json(target / "result.json", result)
        target.rename(out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("batch", "inventory", "first", "second", "weights", "crop-weights", "checkpoint", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--prior", type=Path, help="v29 training folder for the hard-negative run")
    print(run(**vars(parser.parse_args())))
