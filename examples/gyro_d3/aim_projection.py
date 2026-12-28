"""Offline only. Transfer D3 center errors to six hypothetical D2 positions.

A position is a counterfactual reuse of the same detection, not an independent
trial. Optional translated stills test the picker only. Neither path models
actual tracking, latency, hardware variation or trim.
"""
import argparse
from collections import Counter
from itertools import product
from math import hypot
from pathlib import Path
import sys
import zipfile

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from balloon import detect
from click_lock import History, choose, same_axes
from click_plan import click_target
import evaluate
import geometry
from point_model import plan, predict


OFFSETS = tuple(product((-36, 36), (0, -18, 18)))


def associate(truth, boxes):
    """Keep only isolated edges of the original match graph. Never rematch a fit."""
    edges = [(i, j) for i, label in enumerate(truth) for j, b in enumerate(boxes)
             if evaluate.match([label], [(b.x, b.y, b.h)])]
    labels = Counter(i for i, _ in edges)
    detections = Counter(j for _, j in edges)
    pairs = [(truth[i], boxes[j]) for i, j in edges if labels[i] == detections[j] == 1]
    counts = Counter(labels=len(truth), pairs=len(pairs),
                     fp=len(boxes)-len(detections), fn=len(truth)-len(labels),
                     ambiguous_labels=len(labels)-len(pairs),
                     ambiguous_boxes=len(detections)-len(pairs))
    return pairs, counts


def _target(x, y):
    try:
        return click_target(x, y, profile="precision")
    except ValueError:
        return None


def _error(target, dx, dy):
    if target is None:
        return None
    x, y = predict(*plan(*target, profile="precision"))
    return hypot(x-dx, y-dy)


def project(label, box, aligned):
    """Compare both quantized endpoints against the same true offset, in pixels."""
    x, y, _ = label
    for dx, dy in OFFSETS:
        first = _target(dx + (box.x-x), dy + (box.y-y))
        second = None if aligned is None else _target(dx + (aligned.x-x), dy + (aligned.y-y))
        if not same_axes(first, second):
            second = None
        yield _error(first, dx, dy), _error(second, dx, dy)


def score(source, label_path):
    labels = evaluate.read_labels(label_path)
    totals = Counter(frames=len(labels))
    rows = []
    for index, image in evaluate.frames(source, labels):
        if image.shape[:2] != (1080, 1920):
            image = cv.resize(image, (1920, 1080))
        boxes = [b for b in detect(image, refine=True) if b.score >= .70]
        pairs, counts = associate(labels[index], boxes)
        totals.update(counts)
        for truth, box in pairs:
            aligned = geometry.bounded(box, geometry.align(image, box))
            rows.extend(project(truth, box, aligned))
    return totals, rows


def _summary(name, values):
    valid = [e for e in values if e is not None]
    line = (f"{name}　有効{len(valid)}　拒否{len(values)-len(valid)}"
            f"　5px以内{sum(e <= 5 for e in valid)}件")
    if valid:
        median, p95 = np.percentile(valid, [50, 95])
        line += f"　中央値{median:.2f}px　p95 {p95:.2f}px"
    return line


def report(counts, rows):
    common = [(a, b) for a, b in rows if a is not None and b is not None]
    lines = [
        "D3認識後の仮想投影。precision初回の公称値による推定で、実機結果ではありません。",
        f"{counts['frames']}枚　正解{counts['labels']}個　1対1の採用{counts['pairs']}個",
        f"除外　誤認{counts['fp']}個　見逃し{counts['fn']}個"
        f"　曖昧な正解{counts['ambiguous_labels']}個・検出{counts['ambiguous_boxes']}個",
        f"各検出を横±36px・縦0/±18pxに再利用　全{len(rows)}通り　共通有効{len(common)}通り",
    ]
    for prefix, data in (("全体", rows), ("共通", common)):
        for i, method in enumerate(("元中心", "輪郭補正")):
            lines.append(_summary(f"{prefix} {method}", [pair[i] for pair in data]))
    return "\n".join(lines)


def placed_error(still, center, edges):
    """Synthetic 60 Hz picker test. The translated still is a private copy."""
    history = History(edges=edges)
    for f in range(5):
        # A changing calibration mark outside the detection crop identifies
        # synthetic frames. This is not a test of freeze detection or motion.
        still[120,80,1] = f
        boxes = history.feed(f/60,still)
    pick = choose(boxes,center)
    if pick is None:
        return None
    return hypot(pick.box.x-center[0],pick.box.y-center[1])


def placements(source, label_path):
    """Translate the true center first, then run detection and selection anew."""
    labels = evaluate.read_labels(label_path)
    rows = []
    for index, image in evaluate.frames(source, labels):
        if image.shape[:2] != (1080,1920):
            image = cv.resize(image, (1920,1080))
        for x,y,_ in labels[index]:
            for dx,dy in ((36,0),(-36,0),(36,-18),(-36,18)):
                center = (960+dx,540+dy)
                shift = np.float32([[1,0,center[0]-x],[0,1,center[1]-y]])
                still = cv.warpAffine(image,shift,(1920,1080))
                rows.append(tuple(placed_error(still,center,opt) for opt in (False,True)))
    return rows


def placement_report(rows):
    common = [(a,b) for a,b in rows if a is not None and b is not None]
    lines = [f"静止画を4位置に移した仮想クリック。全{len(rows)}通り　共通有効{len(common)}通り",
             "正解中心をクリックしたときの検出誤差。実動画の静止判定・実機の到達は未評価。"]
    for i, method in enumerate(("元中心","輪郭補正")):
        lines.append(_summary(f"全体 {method}", [pair[i] for pair in rows]))
        lines.append(_summary(f"共通 {method}", [pair[i] for pair in common]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ローカル画像でD3中心誤差とD2初回入力の影響を推定します。")
    parser.add_argument("source", type=Path, help="ZIPか画像ディレクトリ")
    parser.add_argument("--labels", required=True, type=Path, help="evaluate.py と同形式の正解JSON")
    parser.add_argument("--placements", action="store_true", help="画像を平行移動してクリック判定も比較")
    args = parser.parse_args(argv)
    cv.setNumThreads(2)
    try:
        print(report(*score(args.source, args.labels)))
        if args.placements:
            print(placement_report(placements(args.source, args.labels)))
    except evaluate.EvaluationError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, EOFError, RuntimeError, zipfile.BadZipFile, cv.error):
        parser.error("推定できません。画像と正解JSONを確認してください。")


if __name__ == "__main__":
    main()
