"""D2 timing test. A G1 message can only label an unchanged, held report.
The two timestamps in the pipe record refer to one Pi monotonic clock.
"""
import math
from statistics import median

# Within each pair, vary the presence of a pre-cue exchange, then swap
# conditions in the second pass. This is a timing diagnostic, not control.
PRIME = (1,4,5,8,9,12)
DIRECTION = {"右":"R","左":"L"}


def expiry(index, frame, direction, ack):
    if (direction not in DIRECTION or ack["index"] != index or ack["held"] is not True
            or not frame <= ack["send"] <= ack["back"] <= frame+.050
            or not ack["stop_us"] <= ack["seen_us"] <= ack["reply_us"]
            or not ack["stop_us"] <= ack["read_us"] <= ack["reply_us"]):
        return None
    # The Pi's reply predates Mac receipt. Using it as our time base
    # consumes the return path twice, conservatively. Reserve another ms
    # for drift/quantization. Never extend the deadline during transport.
    age = math.ceil((ack["back"]-frame)*1e6)
    if (age >= 49000 or ack["reply_us"]-ack["stop_us"] < 100000+age
            or ack["reply_us"]-ack["seen_us"] > 40000
            or ack["back"]-ack["send"]+(ack["reply_us"]-ack["seen_us"])/1e6 > .050):
        return None
    return ack["reply_us"] + 49000 - age


def forward(link, clock, index, frame, direction, ack, *, live_guard=None):
    deadline = expiry(index,frame,direction,ack)
    sent = clock()
    if deadline is None or not ack["back"] <= sent <= frame+.049:
        return None
    if live_guard is not None:
        if not live_guard(index,frame,direction):
            return None
        sent = clock()
        if not ack["back"] <= sent <= frame+.049:
            return None
        result = link.trim(index,DIRECTION[direction],deadline)
    else:
        result = link.gate(index,DIRECTION[direction],deadline)
    return dict(result,send=sent,back=clock(),expiry_us=deadline,direction=DIRECTION[direction])


def verify(index, frame, direction, ack, message, event):
    marked = "gate_dir" in event
    if not message:
        if marked:
            raise ValueError("未送信の判定にPiの記録があります。")
        return
    expected = expiry(index,frame,direction,ack)
    if (expected is None or message["index"]!=index or message["expiry_us"]!=expected
            or message["direction"]!=DIRECTION[direction] or type(message["queued"]) is not bool
            or not ack["back"] <= message["send"] <= frame+.049
            or not message["send"] <= message["back"]
            or not ack["reply_us"] <= message["read_us"] <= message["reply_us"]
            or (message["queued"] and message["read_us"]>=expected)):
        raise ValueError("判定の方向、時刻、または期限が不正です。")
    if marked and (not message["queued"] or event["gate_dir"] != message["direction"]
                   or event["end"]!="timeout" or event["stop_us"] != ack["stop_us"]
                   or not event["stop_us"]+100000 <= event["gate_read_us"]
                   or not event["gate_read_us"] <= event["gate_write_us"] < expected
                   or message["read_us"] > event["gate_write_us"]
                   or event["gate_write_us"] >= event["release_read_us"]):
        raise ValueError("Pi上の受理記録と送信内容が一致しません。")


def describe(data,bounds,valid):
    probes = data["prime"]
    sent = data["forward"]
    acks = data["acks"]
    wanted = [f"P{i:02d}" for i in PRIME]
    if (not set(probes) <= set(wanted) or not set(sent) <= set(acks)
            or data.get("gate_test") != 1):
        raise ValueError("事前通信または判定の試行番号が不正です。")
    lines=["D2 判定の伝達試験　USBへの追加補正は0件"]
    attempts=queued=marked=qualified=0
    times=[]
    for index,e in enumerate(data["pi"]["events"],1):
        key = f"P{index:02d}"
        msg,guess,ack = sent.get(key),data["observations"].get(key),acks.get(key)
        if not guess or not ack:
            if "gate_dir" in e or msg:
                raise ValueError("照会のない受理記録があります。")
            continue
        decision = guess["decision"]
        frame = guess["frame"]
        verify(index,frame,decision,ack,msg,e)
        if decision not in DIRECTION:
            continue
        attempts += 1
        if not msg:
            outcome="未送信"
        elif not msg["queued"]:
            outcome="Pi側で転送見送り"
        else:
            queued+=1
            outcome="転送済み、受理なし"
        if "gate_dir" in e:
            marked+=1
            lo,hi = bounds(data,e["gate_write_us"])
            outcome="受理あり、事後評価保留"
            if key in valid and 0 <= lo-frame <= hi-frame <= .050:
                ms=1000*((lo+hi)*.5-frame)
                qualified+=1
                times.append(ms)
                outcome=f"受理確認 {ms:.2f}ms"
        lines.append(f"{key} {decision}  {outcome}")
    lines.append(f"方向候補 {attempts}  パイプ転送 {queued}  Pi受理 {marked}  判定・時刻確認済み {qualified}")
    if times:
        lines.append(f"判定映像受信から受理レポートのUSB書込完了まで中央値 {median(times):.2f}ms")
    for warm,label in ((True,"事前通信あり"),(False,"事前通信なし")):
        keys=[f"P{i:02d}" for i in range(1,13) if (i in PRIME)==warm]
        vals=[1000*(acks[k]["back"]-acks[k]["send"]) for k in keys if k in acks]
        n=sum(0 <= acks[k]["back"]-data["observations"][k]["frame"] <= .050
              for k in keys if k in acks)
        extra=f"  照会往復中央値 {median(vals):.2f}ms  最大 {max(vals):.2f}ms" if vals else ""
        lines.append(f"{label}  画像受信から照会完了50ms以内 {n}/6  照会 {len(vals)}回{extra}")
    if len(probes)!=6:
        lines.append("事前通信の不足あり。条件比較は保留。")
    return lines
