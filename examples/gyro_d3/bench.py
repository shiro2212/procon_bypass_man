"""Paired, offline D3 + D2 experiment. No stored input, live video or device."""
from collections import Counter
import json
from statistics import median
import argparse
import cv2 as cv

from rehearse import Response, card_seed, run


def compare(long_first=False):
    # Separate stage-one and stage-two step counts to avoid rewarding a
    # calibration method solely because the simulator repeated its input.
    for target in ((100,-30),(-100,30)):
        seed = card_seed(*target)
        for gain in (.03375,.0375,.044):
            for change in (0,-1,1):
                for adapt in (False,True):
                    row = run(seed,"precision",Response(gain),staged=True,truth=target,
                              adapt=adapt,long_first=long_first,second=Response(gain,change))
                    yield dict(target=target,**row)


def drift(long_first=False):
    """Separate stress cases. Vary response across the two virtual holds."""
    for target in ((97,-27),(-103,27)):
        seed = card_seed(*target)
        for i,first in enumerate((.034,.038,.043)):
            for j,second in enumerate((.034,.038,.043)):
                for adapt in (False,True):
                    a = Response(first,step_change=(i+j)%3-1,lag_frames=7)
                    b = Response(second,step_change=(j-i)%3-1,lag_frames=8,
                                 pitch_factor=(.92,1.,1.08)[j],trim_px=(0.,2.5,2.6)[i])
                    row = run(seed,"precision",a,staged=True,truth=target,
                              adapt=adapt,long_first=long_first,second=b)
                    yield dict(target=target,**row)


def summarize(rows):
    lines = ["合成校正図。実機の成功率ではありません。"]
    for adapt in (False,True):
        for same in (True,False):
            group = [r for r in rows if r["adapt"]==adapt and
                     (r["second_assumptions"]["step_change"]==r.get("assumptions",{}).get("step_change",0))==same]
            errors = [r["truth_error_px"] for r in group if r["status"]=="simulated"]
            adjusted = sum(any(t["rescaled"] for t in r["stages"]) for r in group)
            stops = Counter(r.get("reason","不明") for r in group if r["status"]=="stopped")
            label = "実移動で強度調整" if adapt else "残距離のみ"
            text = f"{label}　段数{'同一' if same else '変化'}　完了 {len(errors)}/{len(group)}　強度変更 {adjusted}"
            if errors:
                text += (f"　既知の中心から5px以内 {sum(e<=5 for e in errors)}/{len(group)}"
                         f"　完了時誤差の中央値 {median(errors):.2f}px　最大 {max(errors):.2f}px")
            lines.append(text)
            if stops:
                lines.append("  停止 "+str(dict(stops)))
        population = [r for r in rows if r["adapt"]==adapt]
        errors = [r["truth_error_px"] for r in population if r["status"]=="simulated"]
        if errors:
            lines.append(f"{label}　全条件　5px以内 {sum(e<=5 for e in errors)}/{len(population)}"
                         f"　完了時誤差の中央値 {median(errors):.2f}px　最大 {max(errors):.2f}px")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="オフラインの2段階試験を比較します。")
    parser.add_argument("--json",action="store_true")
    parser.add_argument("--drift",action="store_true",help="2回の間で横・縦の応答や遅延が変わる別条件")
    parser.add_argument("--long-first",action="store_true",help="初段を60pxで試算")
    args = parser.parse_args()
    cv.setNumThreads(2)
    data = list((drift if args.drift else compare)(args.long_first))
    if args.json:
        print(json.dumps(data,ensure_ascii=False,allow_nan=False))
    else:
        print(*summarize(data),sep="\n")
