"""Offline D3 scoring only. Never extract, transmit, or save frames.

Label keys index the lexically sorted relative paths ending in lowercase
.jpg, starting at zero. Each value lists [center x, center y, full height]
in 1920x1080 pixels. [] is a negative frame. Unlabeled frames are skipped.
"""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from math import hypot
from pathlib import Path
import re
import zipfile

import cv2 as cv
import numpy as np

from balloon import detect


class EvaluationError(ValueError):
    """Messages safe to print: no local paths, filenames or raw label text."""


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise EvaluationError("正解JSONのキーが重複しています。")
    return obj


def read_labels(path):
    if not path.is_file():
        raise EvaluationError("ローカルの正解JSONを指定してください。")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    except (UnicodeError, json.JSONDecodeError):
        raise EvaluationError("正解JSONを読み取れません。") from None
    if not isinstance(data, dict) or not data:
        raise EvaluationError("正解JSONには1枚以上の番号と正解リストが必要です。")
    result = {}
    for key, boxes in data.items():
        if not re.fullmatch(r"0|[1-9][0-9]*", key) or not isinstance(boxes, list):
            raise EvaluationError("キーは0始まりの整数表記、値はリストで指定してください。")
        seen = set()
        for b in boxes:
            if not (isinstance(b, list) and len(b) == 3
                    and all(type(v) in (float, int) for v in b)
                    and 192 <= b[0] <= 1728 and 108 <= b[1] <= 972 and 60 <= b[2] <= 330):
                raise EvaluationError(f"#{key} 正解は中央80%の [x,y,全高60〜330] を指定してください。")
            if tuple(b[:2]) in seen:
                raise EvaluationError(f"#{key} 正解の中心が重複しています。")
            seen.add(tuple(b[:2]))
        result[int(key)] = boxes
    return result


def frames(source, labels):
    with ExitStack() as stack:
        if source.is_dir():
            names = sorted(p.relative_to(source).as_posix() for p in source.rglob("*")
                           if p.name.endswith(".jpg") and p.is_file())

            def load(name):
                path = source / name
                if path.is_symlink():
                    raise EvaluationError("画像のシンボリックリンクは使用できません。")
                return path.read_bytes()
        elif source.is_file():
            archive = stack.enter_context(zipfile.ZipFile(source))
            names = sorted(name for name in archive.namelist() if name.endswith(".jpg"))
            load = archive.read
        else:
            raise EvaluationError("ローカルのZIPか画像ディレクトリを指定してください。")
        if len(names) != len(set(names)):
            raise EvaluationError("ZIP内の画像名が重複しています。")
        if max(labels) >= len(names):
            raise EvaluationError(f"正解の番号が範囲外です。.jpg の画像数は{len(names)}枚です。")
        for index in sorted(labels):
            raw = load(names[index])
            frame = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR) if raw else None
            if frame is None or frame.shape[0] < 540 or frame.shape[1]*9 != frame.shape[0]*16:
                raise EvaluationError(f"#{index} 16:9・540p以上の画像を読み取れません。")
            yield index, frame


def match(truth, predicted):
    """Maximize matches, then minimize total center error without reusing boxes."""
    edges = {}
    for i, (x, y, h) in enumerate(truth):
        for j, (u, v, height) in enumerate(predicted):
            distance = hypot(u-x, v-y)
            if .65*h <= height <= 1.5*h and distance <= max(8, .15*h):
                edges[i, j] = distance
    # Shortest augmenting paths. A matched prediction may be reassigned by
    # subtracting its previous cost on the reverse edge. Nearest-first alone
    # can steal the only valid match for a neighboring balloon.
    owner = {}
    while True:
        previous = {i: j for j, i in owner.items()}
        costs = {i: 0. for i in range(len(truth)) if i not in previous}
        reached = {}
        for _ in range(len(owner)+1):
            for (i, j), distance in edges.items():
                if i not in costs or owner.get(j) == i:
                    continue
                total = costs[i] + distance
                if j in reached and total >= reached[j][0]-1e-9:
                    continue
                reached[j] = total, i
                if j in owner:
                    k = owner[j]
                    costs[k] = total - edges[k, j]
        end = min((j for j in reached if j not in owner),
                  key=lambda j: reached[j][0], default=None)
        if end is None:
            return tuple(edges[i, j] for j, i in owner.items())
        while end is not None:
            owner[end] = reached[end][1]
            end = previous.get(owner[end])


@dataclass(frozen=True)
class FrameScore:
    index: int
    errors: tuple
    fp: int
    fn: int


def evaluate(source, label_path, *, refine=False):
    labels = read_labels(label_path)
    rows = []
    for index, frame in frames(source, labels):
        scale = 1080 / frame.shape[0]
        predicted = []
        boxes = detect(frame,refine=True) if refine else detect(frame)
        for d in boxes:
            if not (0 <= d.score <= 1 and 0 <= d.x < frame.shape[1]
                    and 0 <= d.y < frame.shape[0] and 0 < d.h <= frame.shape[0]):
                raise EvaluationError(f"#{index} 検出結果の値が不正です。")
            if d.score >= .70:
                predicted.append((d.x*scale, d.y*scale, d.h*scale))
        truth = labels[index]
        errors = match(truth, predicted)
        rows.append(FrameScore(index, errors, len(predicted)-len(errors), len(truth)-len(errors)))
    return rows


def report(rows):
    errors = [e for row in rows for e in row.errors]
    tp, fp, fn = len(errors), sum(r.fp for r in rows), sum(r.fn for r in rows)
    negative = [r for r in rows if not r.errors and not r.fn]
    lines = ["D3 1920×1080換算　score≧0.70　中心誤差≦max(8px, 全高×0.15)　高さ比0.65〜1.5"]
    for r in rows:
        lines.append(f"#{r.index} TP={len(r.errors)} FP={r.fp} FN={r.fn}")
    precision = f"{tp/(tp+fp):.1%}" if tp+fp else "—"
    recall = f"{tp/(tp+fn):.1%}" if tp+fn else "—"
    lines += [f"全{len(rows)}枚　正解{tp+fn}個　TP={tp} FP={fp} FN={fn}　適合率 {precision}　再現率 {recall}",
              f"負例{len(negative)}枚　誤検出あり {sum(r.fp > 0 for r in negative)}枚"]
    if errors:
        median, p95 = np.percentile(errors, [50, 95])
        lines.append(f"TP中心誤差　5px以内 {sum(e <= 5 for e in errors)}/{tp}　"
                     f"中央値 {median:.2f}px　p95 {p95:.2f}px")
    else:
        lines.append("TP中心誤差　対象なし")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ローカル静止画でD3の検出結果を採点します。")
    parser.add_argument("source", type=Path, help="ZIPか画像ディレクトリ。階層込みの .jpg 名で辞書順")
    parser.add_argument("--labels", required=True, type=Path, help="0始まりの番号と正解リストのJSON")
    parser.add_argument("--refine",action="store_true",help="横中心の候補を近傍加重平均で評価")
    args = parser.parse_args(argv)
    try:
        rows = evaluate(args.source, args.labels,refine=args.refine)
    except EvaluationError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, EOFError, RuntimeError, zipfile.BadZipFile, cv.error):
        parser.error("採点できません。画像と正解JSONを確認してください。")
    if args.refine:
        print("D3 横中心の近傍加重平均（比較用）")
    print(report(rows))


if __name__ == "__main__":
    main()
