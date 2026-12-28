"""Score a held, one-report feedback trial from saved numeric observations.

The first plateau is the position available to the online decision. It is
not a simultaneous uncorrected control. Never feed the endpoint back into
the controller. The baseline D1 single-burst scorer excludes second bursts.
"""
from math import isfinite
from statistics import median, mean

COLUMNS = ("id","trial","target_px","count","candidate","delta_gz","pos_px",
           "endpoint_px","residual_px","end_residual_px","improvement_px",
           "to_trim_ms","trim_until_neutral_ms","reason")


def endpoint(fs,guess):
    base = [f.x for f in fs if f.t < -.03]
    y0 = median(f.y for f in fs if f.t < -.03)
    if (len(base)<8 or fs[0].t>-.55 or fs[-1].t<2.40 or
            any(f.dropped or f.method=="lost" or f.reason=="disagreement"
                or not .5 <= f.quality <= 1 or not isfinite(f.x) or
                not abs(f.y-y0) <= 2 for f in fs)):
        raise ValueError("背景追跡・縦変化・取得を確認")
    if any(not .010 < b.pts-a.pts < .024 or not 0 < b.received-a.received < .040
           for a,b in zip(fs,fs[1:])):
        raise ValueError("映像間隔が不安定")
    x0=median(base)
    tail=[x0-f.x for f in fs if f.t>=1.95]
    if len(tail)<8 or max(abs(x-median(tail)) for x in tail)>1.2:
        raise ValueError("終点が不安定")
    # Limit the variation before the extra report could have taken effect.
    # The final position itself can be worse than the starting position.
    if any(abs((x0-f.x)-guess["x"])>1.2 for f in fs
           if 0 <= f.received-guess["frame"] <= .050):
        raise ValueError("追加前の位置が不安定")
    return median(tail)


def score(rows,data,groups,bounds,model,gate,*,comparison=None,offsets=None,verified=None):
    plan = model.PLAN if comparison is None else comparison
    guesses,acks,sent = data["observations"],data["acks"],data["forward"]
    if (data.get("trim_test")!=1 or data["version"]!=2 or data["prime"]
            or tuple(data["shadow_px"])!=plan or tuple(groups)!=model.KEYS
            or not set(sent)<=set(acks)<=set(guesses)<=set(groups)
            or data["pi"]["idle_errors"]!=data["pi"].get("startup_errors",0)):
        raise ValueError("追加補正の試験形式またはUSB復帰確認が不正です。")
    lines=["D2 水平微調整　押下中に1レポートまで　単位px、右が正"]
    if data["pi"]["idle_errors"]:
        lines.append(f'起動時のUSB待ち時間切れ{data["pi"]["idle_errors"]}件。全体は保留。復帰後のみ集計。')
    results=[]
    for i,(key,goal,e,base) in enumerate(zip(model.KEYS,plan,data["pi"]["events"],rows),1):
        f=groups[key]
        rec,ack,msg=guesses.get(key),acks.get(key),sent.get(key)
        failures=[]
        offset=offsets[i-1] if offsets is not None else None
        reconstructed=model.simulate(f,goal,offset=offset,failures=failures)
        if ((rec is None)!=(reconstructed is None)
                or (rec and any(rec[k]!=v for k,v in reconstructed.items()))):
            raise ValueError(f"{key} 保存した判定を再現できません。")
        if offsets is not None:
            goal=rec["x"]+offset if rec else None
        adjusted="gate_dir" in e
        if (adjusted!=("trim_stop_us" in e) or (adjusted and not msg)
                or (msg and (not rec or not ack or not 5<abs(rec["residual"])<=15))):
            raise ValueError(f"{key} 追加補正の履歴が一致しません。")
        if msg:
            gate.verify(i,rec["frame"],rec["decision"],ack,msg,e)
        item=dict(id=key,trial=base["trial"],target_px=goal,count=e["count"],
                  candidate=rec["decision"] if rec else "なし",delta_gz=0,reason="")
        results.append(item)
        if adjusted:
            if (e["gate_dir"] not in ("R","L") or
                    not e["gate_write_us"]<e["trim_stop_us"]<=e["release_us"]):
                raise ValueError(f"{key} 追加補正の終了確認が不正です。")
            lo,hi=bounds(data,e["gate_write_us"])
            item.update(delta_gz=-60 if e["gate_dir"]=="R" else 60,
                        to_trim_ms=((lo+hi)*.5-rec["frame"])*1000,
                        trim_until_neutral_ms=(e["trim_stop_us"]-e["gate_write_us"])/1000)
        state="追加あり" if adjusted else ("見送り" if rec and rec["decision"]!="不要" else "追加なし")
        try:
            if e["end"]!="timeout" or e["count"]!=(6 if e["trial"]<=10 else 12):
                raise ValueError("途中解除または件数未達")
            if not rec or not ack:
                if offsets is not None:
                    raise ValueError(failures[0] if failures else "映像判定または押下照会なし")
                raise ValueError("映像判定または照会なし")
            reason=model.check(rec,ack,e,bounds(data,e["stop_us"]),bounds(data,e["write_us"]),
                               bounds(data,e["release_read_us"]),i)
            if reason:
                raise ValueError(reason)
            if (base["sync_half_ms"]>2 or bounds(data,ack["read_us"])[1]<ack["send"]
                    or bounds(data,ack["reply_us"])[0]>ack["back"]
                    or ack["back"]-bounds(data,ack["seen_us"])[0]>.050):
                raise ValueError("押下・時刻不確実")
            if adjusted:
                if not (rec["frame"]<=lo<=hi<=rec["frame"]+.050 and hi-lo<=.004
                        and item["trim_until_neutral_ms"]<=50):
                    raise ValueError("追加または停止時刻が不確実")
            # A later tracking failure may invalidate only the terminal
            # result. A short-window score still requires full input checks.
            if verified is not None and adjusted:
                verified.add(key)
            # Apply exactly the same video checks to both arms of a pair.
            if adjusted or comparison is not None:
                end=endpoint(f,rec)
            else:
                if base["reason"]:
                    raise ValueError(base["reason"])
                end=base["endpoint_px"]*(1 if goal>0 else -1)
            residual=goal-end
            diff=abs(rec["residual"])-abs(residual)
            item.update(pos_px=rec["x"],endpoint_px=end,residual_px=rec["residual"],
                        end_residual_px=residual,improvement_px=diff)
            lines.append(f'{key} 目標 {goal:+g}  {state}  残差 {rec["residual"]:+.2f} → {residual:+.2f}  縮小量 {diff:+.2f}')
        except ValueError as exc:
            item["reason"]=str(exc)
            lines.append(f"{key} {state}  保留  {exc}")
    written=[r for r in results if r["delta_gz"]]
    checked=[r for r in written if not r["reason"]]
    good=[r for r in results if not r["reason"]]
    lines.append(f'方向候補 {sum(r["candidate"] in gate.DIRECTION for r in results)}  送信 {len(sent)}  '
                 f'追加書込 {len(written)}（右{sum(r["delta_gz"]<0 for r in written)}／左{sum(r["delta_gz"]>0 for r in written)}）'
                 f'  追加前後の比較 {len(checked)}件  全体の有効数 {len(good)}/12')
    if checked:
        lines.append("追加した回の平均絶対誤差 "
                     f'{mean(abs(r["residual_px"]) for r in checked):.2f} → '
                     f'{mean(abs(r["end_residual_px"]) for r in checked):.2f}px  '
                     f'映像受信→追加書込中央値 {median(r["to_trim_ms"] for r in checked):.2f}ms')
        lines.append("絶対誤差の変化  " + "  ".join(
            f'{name} {sum(fn(r["improvement_px"]) for r in checked)}' for name,fn in
            (("縮小",lambda x:x>1.3),("±1.3px以内",lambda x:abs(x)<=1.3),("拡大",lambda x:x < -1.3))))
    if good:
        lines.append(f'終点が5px以内 {sum(abs(r["end_residual_px"])<=5 for r in good)}/{len(good)}')
    lines.append("画像推定値の前後比較。自然な揺れや残留移動も含みます。Piの終了集計も確認。")
    return results,lines
