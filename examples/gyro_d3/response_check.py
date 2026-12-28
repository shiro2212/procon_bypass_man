"""Read-only horizontal sensitivity check using past endpoints and labeled stills.

For each label transfer the measured detection error to X=+/-36, Y=0.
Pair each legal initial command with *each* observed gain in its direction.
Endpoints from separate input settings are never pooled. No click, trim,
timing, tracking or outcome of a new controller input is simulated here.
"""
import argparse
from math import isfinite
from pathlib import Path
import sys
import zipfile

import cv2 as cv

import aim_projection as projection
from click_lock import same_axes
from click_plan import click_target
from point_model import plan
import point_benchmark as history


def anchors(folders, low, pi_line=None):
    """Reuse the D2 benchmark replay and the original low-strength checks."""
    strong = {1: [], -1: []}
    for rows in history.sessions(folders):
        for row, x in zip(rows,history.PLAN):
            if abs(x) == 60 and history.eligible(row,12):
                strong[1 if x>0 else -1].append(row["endpoint_px"])
    strength = history.low_strength
    keys = strength.IDS
    groups, size = strength.read_groups(Path(low)/"frames.csv",keys,key=str)
    if (size != (1920,1080) or tuple(groups) != keys or any(
            groups[a][-1].pts >= groups[b][0].pts for a,b in zip(keys,keys[1:]))):
        raise ValueError("低強度系列の時刻か解像度が不正です。")
    rows = [strength.sample(key,groups[key],size[0]) for key in keys]
    if pi_line is not None:
        rows = strength.matched_rows(rows,pi_line)
    _, threshold = strength.summarize(rows,size[0],matched=pi_line is not None)
    if threshold is None:
        raise ValueError("対照の不足または揺れが大きすぎます。")
    weak = {d: [d*r["move"] for r in rows if r["command"]==80*d and not r["reason"]]
            for d in (1,-1)}
    for v in (*strong.values(), *weak.values()):
        if not v or not all(isfinite(m) for m in v):
            raise ValueError("左右どちらかに有効な終点がありません。")
    return {80:weak, 160:strong}


def target(label, candidate, sign):
    if candidate is None:
        return None
    x,y,_ = label
    try:
        return click_target(sign*36+(candidate.x-x),candidate.y-y,profile="precision")
    except ValueError:
        return None


def command(point, sign):
    if not point or point[1]:
        return None
    n,gz,_,_ = plan(*point,profile="precision")
    count = -sign*gz
    return count if n == 12 and 80 <= count <= 120 else None


def transfer(label, box, fit, sign):
    base = target(label,box,sign)
    aligned = target(label,fit,sign)
    # Both clicks must be permitted, and the opt-in path cannot add an axis.
    return command(base,sign), command(aligned,sign) if same_axes(base,aligned) else None


def cases(source, label_path):
    labels = projection.evaluate.read_labels(label_path)
    rows = {1:[], -1:[]}
    for idx, image in projection.evaluate.frames(source,labels):
        if image.shape[:2] != (1080,1920):
            image = cv.resize(image,(1920,1080))
        boxes = [b for b in projection.detect(image,refine=True) if b.score>=.70]
        pairs, _ = projection.associate(labels[idx],boxes)
        for truth, box in pairs:
            fit = projection.geometry.bounded(box,projection.geometry.align(image,box))
            for sign in rows:
                rows[sign].append(transfer(truth,box,fit,sign))
    return sum(map(len,labels.values())),rows


def report(total, rows, samples, matched=False):
    yield "横±36px、縦0px。正面の一意対応から、水平単独12件×80～120に限る。"
    yield ("低強度はPi件数照合済み。" if matched else "低強度はPi件数未照合。")
    yield "各方向の終点を強度比例で仮換算。繰り返し使った組合せで、実機の到達率ではありません。"
    for d, name in ((1,"右"),(-1,"左")):
        original = rows[d]
        common = [(a,b) for a,b in original if a is not None and b is not None]
        valid = [sum(pair[i] is not None for pair in original) for i in (0,1)]
        yield (f"{name} 正解{total}　一意{len(original)}　水平条件内 従来{valid[0]} "
               f"輪郭{valid[1]}　共通{len(common)}")
        for strength, positions in samples.items():
            observed = positions[d]
            nominal = [y*96/strength for y in observed]
            yield (f"  {strength}から換算　終点実測{len(observed)}件 "
                   f"{min(observed):.2f}～{max(observed):.2f}px　"
                   f"96の推定 {min(nominal):.2f}～{max(nominal):.2f}px")
            if common:
                for i, mode in enumerate(("従来","輪郭")):
                    errors = [abs(y*pair[i]/strength-36) for pair in common for y in observed]
                    yield (f"    共通 {mode}　5px以内 {sum(v<=5 for v in errors)}/{len(errors)}　"
                           f"平均絶対誤差 {sum(errors)/len(errors):.2f}px　最大 {max(errors):.2f}px")


def main(argv=None):
    parser = argparse.ArgumentParser(description="既存の水平終点を正面検出誤差と組み合わせた感度分析")
    parser.add_argument("folders", nargs="+", type=Path, help="D2水平単発・判定のみ・伝達のみ")
    parser.add_argument("--low",required=True,type=Path)
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--labels",required=True,type=Path)
    parser.add_argument("--pi-stdin",action="store_true",help="同じD1低強度のPi終了集計1行を照合")
    args = parser.parse_args(argv)
    cv.setNumThreads(2)
    try:
        line = sys.stdin.readline() if args.pi_stdin else None
        data = anchors(args.folders,args.low,line)
        print(*report(*cases(args.source,args.labels),data,args.pi_stdin),sep="\n")
    except (OSError,ValueError,LookupError,TypeError,ArithmeticError,RuntimeError,
            EOFError,zipfile.BadZipFile,cv.error):
        parser.error("測定系列または正解画像を確認してください。")


if __name__ == "__main__":
    main()
