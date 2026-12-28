"""D1 tabletop pitch measurements. The cue clock is not an input clock."""
import argparse
import csv
from html import escape
from pathlib import Path
import re
from statistics import median

import numpy as np

from low_chart import STYLE, _trace
from review import read_groups

IDS = tuple(f"V{i:02d}" for i in range(1, 13))
ORDER = (0,160,-160,0,-160,160,0,160,-160,0,-160,160)
LIMITS = (3,3,3,3,6,6,3,6,6,3,3,3)
COMMAND = dict(zip(IDS,ORDER))
LIMIT = dict(zip(IDS,LIMITS))
FIELDS = ("id","command","planned","reports","gyro_ms","hold_ms",
          "height","late","cross","spread","reason","hold_gap","late_gap")


def label(key):
    cmd = COMMAND[key]
    direction = "補正なし" if not cmd else "上160" if cmd>0 else "下160"
    return f"{key} {direction} {LIMIT[key]}件"


def reference_gaps(frames):
    """Audit the vertical displacement with simultaneous initial-frame fits.

    Both fits have their own zero point. Compare only frames observed by
    both methods, with enough independent timestamps in each window.
    """
    def window(lo, hi):
        pairs = []
        for frame in frames:
            if not lo <= frame.t <= hi or frame.quality < .5 or frame.reason != "ok":
                continue
            _, local_y, lq, _, fixed_y, fq = frame.candidates
            if any(x is None or not np.isfinite(x) for x in (local_y, lq, fixed_y, fq)):
                continue
            if .5 <= lq <= 1 and .5 <= fq <= 1 and frame.method in ("local", "advance"):
                pairs.append((frame.t, local_y-fixed_y))
        if len(pairs) < 3 or pairs[-1][0]-pairs[0][0] < .20:
            return None
        return [d for _,d in pairs]

    pre = window(-.85, -.03)
    if pre is None:
        return None, None
    offset = median(pre)

    def gap(start, stop):
        values = window(start, stop)
        if values is None:
            return None
        return float(median(abs(v-offset) for v in values))
    return gap(.90, 1.35), gap(3.40, 4.10)


def sample(key, frames, width):
    row = dict(id=key,command=COMMAND[key],planned=LIMIT[key],reports=None,
               gyro_ms=None,hold_ms=None,height=None,late=None,cross=None,spread=None,trace=[],reason="")
    row["hold_gap"], row["late_gap"] = reference_gaps(frames)
    def reject(message):
        return dict(row,reason=message)

    if len(frames)<60:
        return reject("映像不足")
    t,x,y,q = np.array([(f.t,f.x,f.y,f.quality) for f in frames],dtype=float).T
    if (not np.isfinite(t).all() or t[0]>-.55 or t[-1]<3.90 or np.any(np.diff(t)<=0)
            or np.diff(t).max()>.10 or frames[0].dropped!=frames[-1].dropped):
        return reject("映像の時刻または欠落")
    ok = np.isfinite([x,y,q]).all(axis=0) & (q>=.5) & (q<=1)
    if (ok.mean()<.85 or np.diff(t[ok]).max()>.10
            or sum(f.reason=="disagreement" for f in frames)>=2):
        return reject("背景を追跡できず")
    base = (t<-.03)&ok
    hold = (t>=.90)&(t<=1.35)&ok
    late = (t>=3.40)&ok
    for mask, span in ((base,.42),(hold,.32),(late,.42)):
        if mask.sum()<8 or np.ptp(t[mask])<span:
            return reject("測定区間の追跡不足")
    # With a fixed reticle the scene moves down for an upward camera turn.
    sy, sx = y-np.median(y[base]), np.median(x[base])-x
    row["trace"] = [(float(a),float(b) if v else None) for a,b,v in zip(t,sy,ok)]
    noise = np.hypot(sx,sy)
    scale = width/1920.
    before = (t<0)&ok
    if (np.percentile(noise[base],90)>1.3*scale or t[before][-1]<-.10
            or noise[before][-1]>1.8*scale):
        return reject("合図前に動きあり")
    height = float(np.median(sy[hold]))
    end = float(np.median(sy[late]))
    cross = float(np.median(sx[hold]))
    spread = float(np.percentile(abs(sy[hold]-height),90))
    row.update(height=height,late=end,cross=cross,spread=spread)
    if np.percentile(abs(sx[ok]),95)>max(3*scale,.20*abs(height)):
        return reject("横方向の動き")
    if spread>max(1.5*scale,.12*abs(height)):
        return reject("保持区間の変動")
    # Unsynchronised clocks: a late response or early return can put the
    # excursion entirely outside the nominal window. Flag a sustained larger
    # excursion instead of assigning a zero or small height in that case.
    if COMMAND[key]:
        guard = max(2.5*scale, .35*abs(height))
        for lo, hi in ((.30,.60),(.60,.90),(1.35,1.55),(1.55,1.85),(1.85,2.30),(2.30,2.80)):
            other = ok & (lo <= t) & (t < hi)
            if other.sum() >= 3 and abs(np.median(sy[other])) > abs(height)+guard:
                return reject("保持の測定区間外に大きな変位")
    return row


def parse_pi(line):
    fields = line.strip().split()
    if len(fields)!=13 or fields[0]!="D1縦":
        raise ValueError("同じ試験のD1縦の全12件を指定してください。")
    checks=[]
    for key,part in zip(IDS,fields[1:]):
        m=re.fullmatch(r"(V[0-9]{2})=([0-9]{1,2})件/([0-9]{1,5}ms|\?)/([0-9]{1,5}ms|\?)(時間上限|中断|不足)?",part)
        if not m or m[1]!=key or int(m[2])>LIMIT[key]:
            raise ValueError(f"{key}の番号・件数・形式が一致しません。")
        n=int(m[2])
        ms,hold=(None if v=="?" else int(v[:-2]) for v in (m[3],m[4]))
        reason=m[5] or ""
        if n!=LIMIT[key]:
            reason=reason or "件数不足"
        if not ms or not 1<=ms<=140:
            reason=reason or "受信時刻差を確認"
        if COMMAND[key]:
            if hold is None or not 900<=hold<=2000 or (ms or 0)+hold>2000:
                reason=reason or "保持区間を確認"
        elif hold!=0:
            reason=reason or "対照の保持が不正"
        checks.append((key,n,ms,hold,reason))
    return checks


def matched(rows,line):
    checks=parse_pi(line)
    if tuple(r["id"] for r in rows)!=IDS:
        raise ValueError("Macの縦12回を指定してください。")
    return [dict(r,reports=n,gyro_ms=ms,hold_ms=hold,
                 reason="・".join(s for s in (r["reason"],flag) if s))
            for r,(_,n,ms,hold,flag) in zip(rows,checks)]


def checked(row, phase, width):
    gap = row[phase+"_gap"]
    limit = 1. if phase=="late" else 3.
    return gap is not None and gap <= limit*width/1920.


def summarize(rows,width,paired):
    if (tuple(r["id"] for r in rows)!=IDS or
            any((COMMAND[r["id"]],LIMIT[r["id"]])!=(r["command"],r["planned"]) for r in rows)):
        raise ValueError("試行が不完全です。")
    active=[r for r in rows if not r["reason"]]
    zero=[r for r in active if not r["command"]]
    state="Piの試行行と照合済み（セッション異常は別途確認）" if paired else "映像のみの暫定値（Pi未照合）"
    lines=[f"{state}　有効 {len(active)}/12　補正なし {len(zero)}/4"]
    scale=width/1920.
    bound=None
    if len(zero)>=3:
        worst=max(max(abs(r["height"]),abs(r["late"])) for r in zero)
        proposed=max(.75*scale,worst+.35*scale,3*max(r["spread"] for r in zero))
        if proposed<=2.5*scale:
            bound=proposed
    if bound is None:
        lines.append("対照の不足または揺れのため方向の判定は保留。")
    else:
        lines.append(f"縦の判定幅 ±{bound:.2f}px。各方向を正として集計。")
    if paired and all("中断" in r["reason"] for r in rows):
        lines.append("全試行が中断扱いです。Piの十字右の回数と試験書込なしの回数を先に確認してください。")
    for limit in (3,6):
        for sign,name in ((1,"上"),(-1,"下")):
            g=[r for r in active if r["command"]*sign>0 and r["planned"]==limit]
            desc=f"{name}{limit}件　有効 {len(g)}/2"
            if len(g)==2 and bound is not None:
                n=sum(sign*r["height"]>bound for r in g)
                desc+=f"　保持中の指定方向 {n}/2"
            else:
                desc+="　判定保留"
            if g:
                a=median(sign*r["height"] for r in g)
                b=median(sign*r["late"] for r in g)
                hold_note = "" if all(checked(r,"hold",width) for r in g) else "（参考）"
                tail = (f"{b:+.2f}px" if all(checked(r,"late",width) for r in g)
                        else "保留")
                desc+=f"　保持 {a:+.2f}px{hold_note}　終盤 {tail}"
            lines.append(desc)
    lines.append("固定した初期画像との照合不足や推定のずれがある場合、保持量は参考、終盤の残りは保留。")
    if len(active)!=12:
        lines.append("除外　"+"　".join(r["id"]+" "+r["reason"] for r in rows if r["reason"]))
    lines.append("保持と終盤はMacの押す合図から0.90〜1.35秒と3.40秒以降の中央値。実際の押下・解除の時刻は未同期。終盤も動いている可能性があります。入力遅延は未計測。")
    return lines


def save(folder,rows,size,paired=False):
    lines=summarize(rows,size[0],paired)
    name="matched" if paired else "measurements"
    with (folder/(name+".csv")).open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (folder/("matched.txt" if paired else "summary.txt")).open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    extent=max([1.]+[abs(v) for r in rows for _,v in r["trace"] if v is not None])
    html=['<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          '<title>D1 縦方向の応答</title><style>'+STYLE+'</style><body><main><header><h1>縦方向の保持と解除</h1></header>',
          '<section><h2>方向別の集計</h2><ul class="notes">',*(f'<li>{escape(s)}</li>' for s in lines),'</ul></section>',
          '<section><h2>試行ごとの記録</h2>',
          f'<p>上を正、下を負とした縦変位。軌跡は共通の±{extent:.1f}px。縦線は押す合図。</p>',
          '<p>角速度区間と加速度のみの保持区間はPi受信時刻から集計。対照は加算なし。</p>',
          '<p>保持と終盤の数値は追跡の推定値。「差」は初期画像との直接照合と追跡のずれの中央値。'
          '参考・保留の数値は確定値に使わない。採否は試行全体の基本判定。</p>',
          '<div class="scroll"><table><thead><tr><th>指令</th><th>保持 px</th><th>終盤 px</th><th>角速度区間 ms</th><th>保持区間 ms</th><th>保持の差 px</th><th>終盤の差 px</th><th>軌跡</th><th>採否</th></tr></thead><tbody>']
    for r in rows:
        values=[]
        for key in ("height","late","gyro_ms","hold_ms"):
            v=r[key]
            values.append("—" if v is None else f"{v:+.2f}" if key in ("height","late") else str(v))
        for i,phase in enumerate(("hold","late")):
            gap = r[phase+"_gap"]
            values.append("—" if gap is None else f"{gap:.2f}")
            if values[i] != "—" and not checked(r,phase,size[0]):
                values[i] += " 参考" if phase=="hold" else " 保留"
        html.append(f'<tr><th>{escape(label(r["id"]))}</th>'+''.join(f'<td>{s}</td>' for s in values)
                    +f'<td>{_trace(r["trace"],extent)}</td><td>{escape(r["reason"] or "有効")}</td></tr>')
    html.append("</tbody></table></div></section></main></body></html>")
    with (folder/("matched.html" if paired else "report.html")).open("x",encoding="utf-8") as f:
        f.write("".join(html))
    return lines


def run_vertical(collect,source,folder,tracker_factory,tell,clock):
    rows=[]
    def complete(key,frames,width):
        # Keep the release instruction visible until the next actual cue.
        # Extra lines before the cue can prompt a premature press.
        rows.append(sample(key,frames,width))
    _,(h,w),_,_=collect(source,folder,tracker_factory,tell,clock,IDS,label,complete,vertical=True)
    return save(folder,rows,(w,h))


def replay(folder,line):
    groups,size=read_groups(folder/"frames.csv",IDS,key=str)
    if tuple(groups)!=IDS or any(groups[a][-1].pts>=groups[b][0].pts for a,b in zip(IDS,IDS[1:])):
        raise ValueError("縦試験の時刻と試行数を確認してください。")
    return matched([sample(k,g,size[0]) for k,g in groups.items()],line),size


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="D1縦のPi集計行を標準入力から読み、Macの縦試験と照合")
    parser.add_argument("folder",type=Path)
    parser.add_argument("--save",action="store_true",help="初回だけ別名のmatched集計を保存")
    args=parser.parse_args()
    try:
        rows,size=replay(args.folder,input())
        lines=save(args.folder,rows,size,True) if args.save else summarize(rows,size[0],True)
        print(*lines,sep="\n")
    except (OSError,ValueError,TypeError,KeyError,EOFError,csv.Error) as e:
        parser.error(f"照合できません。{e}")
