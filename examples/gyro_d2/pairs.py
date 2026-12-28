"""Counterbalanced, same-target comparison using the existing Pi trim mode.

Each coarse command runs once with a chance of a single extra report and
once with no extra output. Keep technical misses and unmatched cases visible.
"""
from statistics import mean, median

PLAN = (37,-37,52,-52,68,-68)*2
ACTIVE = (1,4,5,8,9,12)
# Separate local step-response trial. The middle pair reverses the direction
# relative to the coarse movement. No endpoint or future frame defines a goal.
REFERENCE = (30,-30,45,-45,60,-60)*2
OFFSETS = (10,-10,-10,10,10,-10)*2
STEP_ACTIVE = (2,4,5,7,9,12)
STEP_COLUMNS = ("offset_px","ready")
EXTRA = ("pair","arm","delivery","early_px","comparison")
REASONS = {
    "no_ticket":"押下確認なし", "expired":"期限切れ", "not_held":"保持再確認不可",
    "pending_log":"入力更新中", "invalid_log":"ログ不整合", "duplicate":"重複",
    "pipe_invalid":"転送先不一致", "pipe_write":"転送失敗"
}


def early(fs,record):
    # Use decision-frame receipt on both arms. No counterfactual USB timestamp.
    # At this stage a positive value denotes a reduction of the absolute error.
    t=record["frame"]
    windows=[]
    for a,b in ((0.,.060),(.160,.240)):
        xs=[f.x for f in fs if a <= f.received-t <= b]
        if len(xs)<3:
            return None
        windows.append(median(xs))
    x0=median(f.x for f in fs if f.t<-.03)
    goal=record["residual"]+record["x"]
    return abs(goal-x0+windows[0])-abs(goal-x0+windows[1])


def check_ready(data, model, gate, groups, checks):
    if (type(checks) is not dict or not set(data["forward"])<=set(checks)
            or not set(checks)<=set(data["acks"])<=set(data["observations"])<=set(model.KEYS)):
        raise ValueError("追加判定の照合記録が不足しています。")
    for k,obj in checks.items():
        rec,ack=data["observations"][k],data["acks"][k]
        i=model.KEYS.index(k)+1
        frame=next((f for f in groups[k] if f.received==rec["frame"]),None)
        if (frame is None or not isinstance(obj,dict) or type(obj.get("ok")) is not bool
                or type(obj.get("time")) not in (int,float)
                or not ack["back"]<=obj["time"]
                or gate.expiry(i,rec["frame"],rec["decision"],ack) is None
                or (obj["ok"] and not (0<=frame.received-frame.pts<=.025
                        and frame.received<=rec["at"]<=frame.pts+.040
                        and rec["at"]<=ack["send"]<=ack["back"]<=obj["time"]<=rec["frame"]+.049))
                or (k in data["forward"] and (not obj["ok"] or obj["time"]>data["forward"][k]["send"]))):
            raise ValueError("押下照会後の追加判定が一致しません。")


def score(rows,data,groups,bounds,model,gate,trim):
    step="trim_step_px" in data
    offsets=OFFSETS if step else None
    plan=REFERENCE if step else PLAN
    enabled=STEP_ACTIVE if step else ACTIVE
    if step:
        if (type(data["trim_step_px"]) is not list
                or any(type(i) is not int for i in data["trim_step_px"])
                or tuple(data["trim_step_px"])!=OFFSETS):
            raise ValueError("微調整の相対目標が一致しません。")
        check_ready(data,model,gate,groups,data.get("step_checks"))
    elif "step_checks" in data:
        raise ValueError("比較試験の種別が不明です。")
    active=data["trim_pairs"]
    if (type(active) is not list or any(type(i) is not int for i in active)
            or tuple(active)!=enabled or tuple(data["shadow_px"])!=plan):
        raise ValueError("事前指定した順序や目標と一致しません。")
    permitted={model.KEYS[i-1] for i in enabled}
    if not set(data["forward"]) <= permitted:
        raise ValueError("対照試行に追加指示があります。")
    for key,e in zip(model.KEYS,data["pi"]["events"]):
        if key not in permitted and any(k in e for k in ("gate_dir","gate_read_us","gate_write_us","trim_stop_us")):
            raise ValueError("対照試行に追加書込があります。")
    results,raw=trim.score(rows,data,groups,bounds,model,gate,comparison=plan,offsets=offsets)
    lines=["D2 水平微調整の比較　各目標で追加許可1回、対照1回　単位px"]
    if step:
        lines=["D2 追加1レポートの比較　初回移動の静止判定位置から左右10pxを仮目標に設定",
               "初回移動のばらつきを分離。最初から指定した座標への到達精度は対象外。"]
    lines.extend(line for line in raw if line.startswith("起動時"))
    for i,r in enumerate(results):
        key=r["id"]
        rec=data["observations"].get(key)
        msg=data["forward"].get(key)
        arm=key in permitted
        if not arm:
            outcome="対照"
        elif r["delta_gz"]:
            outcome="追加右" if r["delta_gz"]<0 else "追加左"
        elif msg:
            outcome="転送後に追加なし" if msg["queued"] else REASONS.get(msg.get("reason"),"Piで転送見送り")
        elif not rec:
            outcome="判定なし"
        elif abs(rec["residual"])<=5:
            outcome="不要"
        elif abs(rec["residual"])>15:
            outcome="範囲外"
        else:
            outcome="送信見送り"
        r.update(pair=i%6+1,arm="enabled" if arm else "control",delivery=outcome)
        if step:
            ready=data["step_checks"].get(key,{}).get("ok",False)
            r.update(offset_px=offsets[i],ready=ready)
            if not ready and not r["reason"]:
                r["reason"]="照会後の映像・期限の確認なし"
            target=f'静止位置から{offsets[i]:+d}'
        else:
            target=f'目標{r["target_px"]:+d}'
        note="保留　"+r["reason"] if r["reason"] else f'残差 {r["residual_px"]:+.2f} → {r["end_residual_px"]:+.2f}'
        if not r["reason"]:
            r["early_px"]=early(groups[key],rec)
        lines.append(f'{key} {target}  {outcome}  {note}')
    eligible=[]; written=[]; diffs=[]; response=[]
    for j in range(6):
        a,b=results[j],results[j+6]
        if a["arm"]=="control":
            a,b=b,a
        pair=f'{a["id"]}／{b["id"]}'
        if a["reason"] or b["reason"]:
            why="映像・時刻・入力の照合保留"
        elif not all(5<abs(r["residual_px"])<=15 for r in (a,b)):
            why="両方で補正範囲に入らず"
        elif a["residual_px"]*b["residual_px"]<=0:
            why="必要な方向が異なる"
        else:
            eligible.append(pair)
            if not a["delta_gz"]:
                why="許可側で実書込なし"
            else:
                written.append(pair)
                # Positive when the enabled arm improves more than control.
                change=a["improvement_px"]-b["improvement_px"]
                diffs.append(change)
                why=f'終点の縮小量の差 {change:+.2f}px'
                if all(r.get("early_px") is not None for r in (a,b)):
                    short=a["early_px"]-b["early_px"]
                    response.append(short)
                    why+=f'  短時間の差 {short:+.2f}px'
        a["comparison"]=b["comparison"]=why
        lines.append(f'{pair}  {why}')
    if step:
        lines.append(f'終了まで照合できた試行 {sum(not r["reason"] for r in results)}/12')
    lines.append(f'許可6回  送信 {len(data["forward"])}  実書込 {sum(bool(r["delta_gz"]) for r in results)}'
                 f'  両側で同方向の補正対象 {len(eligible)}/6組  実書込と対照の比較 {len(written)}/6組')
    if diffs:
        lines.append(f'終点の縮小量の差  平均 {mean(diffs):+.2f}px  中央値 {median(diffs):+.2f}px')
    if response:
        lines.append(f'判定映像受信後0〜60msと160〜240msの縮小量の差  中央値 {median(response):+.2f}px（{len(response)}組）')
    lines.append("差は許可側の誤差縮小量から対照側を引いた値。対象と書込を確認できた組だけの探索的な比較。")
    return results,lines
