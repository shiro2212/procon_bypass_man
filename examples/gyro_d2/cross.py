"""A preassigned direction crossover, conditional on confirmed single writes.

The early estimate uses only a prefix of the video. Separately keep every
whole-trial rejection. No reads of the terminal position for live control.
"""
from math import isfinite
from statistics import median

# Forward first in C01, C10, C11. Each coarse command has one trial of each
# type. Position is measured in the direction of the extra command.
OFFSETS = (10,10,-10,-10,10,10, -10,-10,10,10,-10,-10)
ACTIVE = tuple(range(1,13))
EXTRA = ("offset_px","pair","arm","ready","delivery","short_px","short_reason",
         "short_contrast_px","end_contrast_px")


def short_motion(fs, rec, direction):
    """Displacement along the requested direction, not absolute error."""
    t=rec["frame"]
    if direction not in (-1,1) or not fs or fs[-1].received<t+.240:
        raise ValueError("短時間の映像不足")
    # Include the first sample at or beyond the window to detect gaps at its edge.
    last=next(i for i,f in enumerate(fs) if f.received>=t+.240)
    prefix=fs[:last+1]
    base=[f for f in prefix if f.t<-.03]
    if len(base)<8 or fs[0].t>-.55 or not any(f.received==t for f in prefix):
        raise ValueError("静止基準または判定フレーム不足")
    x0,y0=median(f.x for f in base),median(f.y for f in base)
    for i,f in enumerate(prefix):
        if (f.dropped or f.method=="lost" or f.reason=="disagreement" or
                not .5<=f.quality<=1 or not abs(f.y-y0)<=2 or
                not all(map(isfinite,(f.x,f.y,f.received,f.pts)))):
            raise ValueError("短時間に追跡不良")
        if i and not (.010<f.pts-prefix[i-1].pts<.024 and
                      .005<f.received-prefix[i-1].received<.028):
            raise ValueError("短時間の映像間隔が不安定")
        if 0<=f.received-t<=.050 and abs(x0-f.x-rec["x"])>1.2:
            raise ValueError("追加直前の位置が不安定")
    windows=[[f.x for f in prefix if a<=f.received-t<=b]
             for a,b in ((0.,.060),(.160,.240))]
    if min(map(len,windows))<3:
        raise ValueError("短時間の標本不足")
    return direction*(median(windows[0])-median(windows[1]))


def score(rows,data,groups,bounds,model,gate,trim,pairs):
    if (type(data["trim_cross"]) is not int or data["trim_cross"]!=1 or
            data.get("trim_step_px")!=list(OFFSETS) or data.get("trim_pairs")!=list(ACTIVE)
            or any(type(n) is not int for n in data["trim_step_px"]+data["trim_pairs"])):
        raise ValueError("方向比較の事前割当が一致しません。")
    checks=data.get("step_checks")
    pairs.check_ready(data,model,gate,groups,checks)
    verified=set()
    results,raw=trim.score(rows,data,groups,bounds,model,gate,comparison=pairs.REFERENCE,
                           offsets=OFFSETS,verified=verified)
    lines=["D2 順方向と逆方向の比較　単位px。追加指示の方向が正。追加なしの対照はありません。"]
    lines.extend(line for line in raw if line.startswith("起動時"))
    for i,r in enumerate(results):
        k=r["id"]
        off=OFFSETS[i]
        msg=data["forward"].get(k)
        ready=checks.get(k,{}).get("ok",False)
        arm="順" if off*pairs.REFERENCE[i]>0 else "逆"
        if r["delta_gz"]:
            state="追加右" if r["delta_gz"]<0 else "追加左"
        elif msg:
            state="転送後に追加なし" if msg["queued"] else pairs.REASONS.get(msg.get("reason"),"転送見送り")
        else:
            state="送信なし"
        r.update(offset_px=off,pair=i%6+1,arm=arm,ready=ready,delivery=state,short_reason="")
        if k not in verified or not ready or not r["delta_gz"]:
            # Never count a missing write as a zero movement.
            r["reason"]=r["reason"] or state
            r["short_reason"]=r["reason"]
        else:
            try:
                r["short_px"]=short_motion(groups[k],data["observations"][k],1 if off>0 else -1)
            except ValueError as exc:
                r["short_reason"]=str(exc)
        short=r["short_reason"] or f'{r["short_px"]:+.2f}'
        end=r["reason"] or f'{r["improvement_px"]:+.2f}'
        lines.append(f'{k} {r["trial"]} {arm} {state}  短時間 {short}  終点の縮小量 {end}')

    lines.append(f'送信 {len(data["forward"])}  実書込 {sum(bool(r["delta_gz"]) for r in results)}/12')
    for name,col,why,out in (("短時間の移動量","short_px","short_reason","short_contrast_px"),
                             ("終点の縮小量","improvement_px","reason","end_contrast_px")):
        same,rev,contrast=[],[],[]
        for a,b in zip(results[:6],results[6:]):
            if a["arm"]=="逆":
                a,b=b,a
            if a[why] or b[why]:
                continue
            same.append(a[col])
            rev.append(b[col])
            diff=a[col]-b[col]
            contrast.append(diff)
            a[out]=b[out]=diff
            lines.append(f'{a["trial"]} {name}  順 {a[col]:+.2f}  逆 {b[col]:+.2f}  順−逆 {diff:+.2f}')
        lines.append(f'{name}  比較成立 {len(contrast)}/6組')
        if contrast:
            lines.append(f'成立組の中央値　順 {median(same):+.2f}  逆 {median(rev):+.2f}  '
                         f'各組の差 {median(contrast):+.2f}')
    lines.append("短時間は判定映像の受信後0〜60msと160〜240msを比較。終点は全区間の追跡に成功した回のみ。")
    return results,lines
