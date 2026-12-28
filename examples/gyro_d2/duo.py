"""Compare 1 versus at most 2 adjacent reports. The original expiry never moves."""
from statistics import median
from threading import Event

ACTIVE=tuple(range(1,13))
TWO=(2,4,5,7,9,12)
OFFSETS=(10,-10,-10,10,10,-10)*2
EXTRA=("offset_px","planned","written","second_ms","delivery","short_px",
       "short_reason","short_contrast_px","end_contrast_px")


class Confirm:
    """Wait on the SSH worker only. No control or I/O on the capture thread."""
    def __init__(self,watch,source,survey):
        self.watch,self.source,self.survey=watch,source,survey
        self.latest,self.sent={},{}
        self.events={f"P{i:02d}":Event() for i in TWO}

    def observe(self,key,frames,cue):
        self.watch(key,frames,cue)
        rec=self.watch.decisions.get(key)
        f=frames[-1]
        if key in self.events and rec and f.received>rec["frame"]:
            self.latest[key]=(f.received,f.pts)
            self.events[key].set()

    def follow(self,index,frame,decision,first):
        key=f"P{index:02d}"
        if key not in self.events or not first["queued"] or key in self.sent:
            return
        worker=self.survey
        # An explicit F2 requires a *different* processed camera sample. The
        # one-shot latch is permanently cancelled on any intervening motion,
        # lost frame or bad timing. Never wait for another chance or retry.
        left=.049-(worker.clock()-frame)
        if not 0<left<=.049 or not self.events[key].wait(left):
            return
        fresh,pts=self.latest[key]
        now=worker.clock()
        if (worker.done.is_set() or worker.error is not None
                or not frame<fresh<=now<=frame+.049 or not 0<=fresh-pts<=.025
                or not self.source.trim_ready(fresh,now)
                or not self.watch.allows(index,frame,decision)):
            return
        send=worker.clock()
        if not (first["back"]<=send<=frame+.049 and fresh<=send<=min(fresh+.025,pts+.040)):
            return
        r=worker.link.second(index,first["direction"],first["expiry_us"])
        self.sent[key]=dict(r,frame=fresh,send=send,back=worker.clock(),
                            direction=first["direction"],expiry_us=first["expiry_us"])


def verify_second(i,fs,rec,first,msg,e):
    has="second_write_us" in e
    if has!=("second_read_us" in e) or (has and not msg):
        raise ValueError("2件目のUSB書込と要求が一致しません。")
    if msg is None:
        return
    if (i not in TWO or not first or first["queued"] is not True or not rec
            or msg["index"]!=i or msg["direction"]!=first["direction"]
            or type(msg["queued"]) is not bool or msg["expiry_us"]!=first["expiry_us"]
            or not first["back"]<=msg["send"]<=rec["frame"]+.049
            or not msg["send"]<=msg["back"]
            or not first["reply_us"]<=msg["read_us"]<=msg["reply_us"]
            or (msg["queued"] and msg["read_us"]>=msg["expiry_us"])):
        raise ValueError("2件目の許可条件または時刻が不正です。")
    v=[f for f in fs if rec["frame"]<=f.received<=msg["frame"]]
    if (len(v)<2 or v[0].received!=rec["frame"] or v[-1].received!=msg["frame"]
            or not msg["frame"]<=msg["send"]<=min(msg["frame"]+.025,v[-1].pts+.040)):
        raise ValueError("2件目を許可する新しい映像がありません。")
    y=median(f.y for f in fs if f.t<-.03)
    for a,b in zip(v,v[1:]):
        if (b.dropped or b.method=="lost" or b.reason=="disagreement" or not .5<=b.quality<=1
                or not .010<b.pts-a.pts<.024 or not .005<b.received-a.received<.028
                or not 0<=b.received-b.pts<=.025 or not abs(v[0].x-b.x)<=.65 or not abs(y-b.y)<=2):
            raise ValueError("2件目の許可前に映像が不安定です。")
    if has and (not msg["queued"] or "gate_write_us" not in e
            or not e["gate_write_us"]<e["second_read_us"]<=e["second_write_us"]<msg["expiry_us"]
            or not msg["read_us"]<=e["second_write_us"]<e["trim_stop_us"]
            or not e["second_write_us"]<e["release_read_us"]):
        raise ValueError("2件目が期限・押下・書込順に一致しません。")


def score(rows,data,groups,bounds,model,gate,trim,pairs,cross):
    second=data.get("second")
    if (data["trim_duo"]!=list(TWO) or data.get("trim_pairs")!=list(ACTIVE)
            or data.get("trim_step_px")!=list(OFFSETS) or "trim_cross" in data
            or any(type(n) is not int for n in data["trim_duo"]+data["trim_pairs"]+data["trim_step_px"])
            or type(second) is not dict or not set(second)<=set(data["forward"])):
        raise ValueError("1件と2件の事前割当を確認できません。")
    checks=data.get("step_checks")
    pairs.check_ready(data,model,gate,groups,checks)
    verified=set()
    results,raw=trim.score(rows,data,groups,bounds,model,gate,comparison=pairs.REFERENCE,
                           offsets=OFFSETS,verified=verified)
    lines=["D2 微調整1件・2件の比較　単位px。指示方向を正として計測。"]
    lines.extend(line for line in raw if line.startswith("起動時"))
    for i,(r,e) in enumerate(zip(results,data["pi"]["events"]),1):
        k=r["id"]
        rec=data["observations"].get(k)
        first,msg=data["forward"].get(k),second.get(k)
        verify_second(i,groups[k],rec,first,msg,e)
        n=2 if "second_write_us" in e else int(bool(r["delta_gz"]))
        plan=2 if i in TWO else 1
        off=OFFSETS[i-1]
        status=""
        if n==2:
            lo,hi=bounds(data,e["second_write_us"])
            r["second_ms"]=1000*((lo+hi)*.5-rec["frame"])
            if not rec["frame"]<=lo<=hi<=rec["frame"]+.050 or hi-lo>.004:
                status="2件目の時計幅または期限超過"
        if n!=plan and not status:
            pending=first if n==0 else msg
            if pending is None:
                status="追加指示なし" if n==0 else "新しい映像・期限を確認できず"
            elif not pending["queued"]:
                status=pairs.REASONS.get(pending.get("reason"),"転送見送り")
            else:
                status="転送後の追加なし"
        r.update(offset_px=off,planned=plan,written=n,delivery=status or "件数一致",short_reason="")
        if status or k not in verified or not checks.get(k,{}).get("ok"):
            # Do not silently relabel an incomplete pair as a one-report test.
            r["reason"]=r["reason"] or status or "照合保留"
            r["short_reason"]=r["reason"]
        else:
            try:
                r["short_px"]=cross.short_motion(groups[k],rec,1 if off>0 else -1)
            except ValueError as exc:
                r["short_reason"]=str(exc)
        short=r["short_reason"] or f'{r["short_px"]:+.2f}'
        end=r["reason"] or f'{r["improvement_px"]:+.2f}'
        lines.append(f'{k} {r["trial"]} {n}/{plan}件  短時間 {short}  終点縮小 {end}')
    lines.append(f'追加1件目 {len(data["forward"])}送信 {sum(r["written"]>=1 for r in results)}書込　'
                 f'2件目 {len(second)}送信 {sum(r["written"]==2 for r in results)}書込')
    for name,col,why,out in (("短時間","short_px","short_reason","short_contrast_px"),
                             ("終点縮小","improvement_px","reason","end_contrast_px")):
        one,two,diff=[],[],[]
        for a,b in zip(results[:6],results[6:]):
            if a["planned"]==2:
                a,b=b,a
            if a[why] or b[why]:
                continue
            one.append(a[col])
            two.append(b[col])
            delta=b[col]-a[col]
            a[out]=b[out]=delta
            diff.append(delta)
            lines.append(f'{a["trial"]} {name}  1件 {a[col]:+.2f}  2件 {b[col]:+.2f}  差 {delta:+.2f}')
        lines.append(f'{name}  比較成立 {len(diff)}/6組')
        if diff:
            lines.append(f'中央値　1件 {median(one):+.2f}  2件 {median(two):+.2f}  組別の差 {median(diff):+.2f}')
            lines.append(f'1.3px超　1件 {sum(v>1.3 for v in one)}/{len(one)}  '
                         f'2件 {sum(v>1.3 for v in two)}/{len(two)}')
    lines.append("目標は初回静止位置から10px。実際の件数が予定に満たない回は比較に含めません。")
    return results,lines
