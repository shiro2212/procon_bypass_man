"""D2 shadow feedback. Default: index and timing checks only.
The optional gate records a direction on the Pi, with no extra HID output.
"""
from math import isfinite
from statistics import mean, median

# The second pass probes both signs of residual, without changing the Pi pulse.
PLAN = (30,-30,45,-45,60,-60,36,-36,39,-39,66,-66)
KEYS = tuple(f"P{i:02d}" for i in range(1,13))


def classify(residual):
    if not isfinite(residual):
        raise ValueError("残差が不正です。")
    if abs(residual) <= 5:
        return "不要"
    return "右" if residual > 0 else "左"


class Detector:
    """A one-shot decision on an observed prefix. Time is in seconds."""
    def __init__(self, target, *, offset=None):
        # In the calibration trial the coarse target supplies only its sign.
        # The new local origin is frozen exactly once, at the first plateau.
        self.offset = offset
        self.reason = ""
        self.sign = 1 if target > 0 else -1
        self.target = target
        self.ready = False
        self.done = False
        self.moves = self.still = 0

    def reject(self, reason):
        self.done = True
        self.reason = reason

    def update(self, frames, cue):
        if self.done:
            return None
        f = frames[-1]
        if not self.ready:
            base = [v for v in frames if v.pts < cue-.03]
            if len(base)<8 or base[-1].pts-base[0].pts < .45:
                return self.reject("開始前の映像不足")
            self.x0 = median(v.x for v in base)
            self.y0 = median(v.y for v in base)
            self.prev = None
            self.ready = True
            window = frames
        else:
            window = [f]
        for v in window:
            p = self.prev
            if v.reason=="disagreement":
                return self.reject("背景追跡の不一致")
            if (v.dropped or not .5 <= v.quality <= 1 or v.method=="lost"
                    or abs(v.y-self.y0)>2 or not all(map(isfinite,(v.pts,v.received,v.x,v.y)))):
                return self.reject("背景追跡・縦変化・取得を確認")
            if p and not .010 < v.pts-p.pts < .024:
                return self.reject(f"映像PTS間隔 {(v.pts-p.pts)*1000:.1f}ms")
            if p and not .005 < v.received-p.received < .028:
                return self.reject(f"映像受信間隔 {(v.received-p.received)*1000:.1f}ms")
            if v.pts<=cue and abs(v.x-self.x0)>1.2:
                return self.reject("合図前の移動")
            self.prev = v
            if v.pts <= cue or not p:
                continue
            # Do not start a late decision close to the yellow release cue.
            if v.pts-cue > .78:
                return self.reject("静止判定が780msの期限を超過")
            step = self.sign*(p.x-v.x)
            if not self.moves and abs(v.x-self.x0) <= 1.2:
                continue
            if 1.2 < step <= 19.2 and not self.still:
                self.moves += 1
                if self.moves==1:
                    self.first = v.received
                    self.step = step
                elif abs(step/self.step-1)>.40 or self.moves>13:
                    return self.reject("移動速度または区間数が範囲外")
            elif abs(step)<=.65 and self.moves>=3:
                self.still += 1
                if self.still==3:
                    self.done = True
                    pos = self.x0-v.x
                    residual = self.target-pos if self.offset is None else self.offset
                    return dict(frame=v.received,first=self.first,x=pos,
                                residual=residual,decision=classify(residual))
            else:
                return self.reject("移動方向・静止条件を確認")
        return None


def simulate(frames, target, *, offset=None, failures=None):
    """Rebuild the decision from prefixes only. No clock or network simulation."""
    detector = Detector(target,offset=offset)
    cue = min(frames,key=lambda f:abs(f.t)).pts
    for i,f in enumerate(frames):
        if f.pts >= cue:
            result = detector.update(frames[:i+1],cue)
            if result is not None or detector.done:
                if result is None and failures is not None:
                    failures.append(detector.reason)
                return result


class Watch:
    def __init__(self,survey,clock,distances=PLAN,*,offsets=None):
        self.survey, self.clock = survey,clock
        self.detectors = {k:Detector(t,offset=None if offsets is None else offsets[i])
                          for i,(k,t) in enumerate(zip(KEYS,distances))}
        self.decisions = {}
        self.arm = None

    def disarm(self):
        self.arm = None

    def allows(self,index,frame,direction):
        return self.arm == (index,frame,direction)

    def __call__(self,key,frames,cue):
        # A newer frame that no longer confirms the plateau cancels a
        # pending one-shot decision. Never arm a second time for this cue.
        if self.arm:
            prev = self.decisions.get(key)
            f = frames[-1]
            if (not prev or f.dropped or not .5 <= f.quality <= 1 or f.method=="lost"
                    or f.reason=="disagreement" or not 0 <= f.received-f.pts <= .025
                    or not .010 < f.pts-frames[-2].pts < .024
                    or not .005 < f.received-frames[-2].received < .028
                    or not abs(self.detectors[key].x0-f.x-prev["x"]) <= .65
                    or not abs(f.y-self.detectors[key].y0) <= 2):
                self.disarm()
        result = self.detectors[key].update(frames,cue)
        if result is None:
            return
        result["at"] = self.clock()
        self.decisions[key] = result
        if 0 <= result["at"]-result["frame"] <= .025:
            index = KEYS.index(key)+1
            if (5 < abs(result["residual"]) <= 15 and 0 <= frames[-1].received-frames[-1].pts <= .025
                    and result["at"]-frames[-1].pts <= .040):
                self.arm = (index,result["frame"],result["decision"])
            self.survey.request(index, result["frame"], result["decision"])


def check(record, ack, event, stop, start, release, index):
    """Conservative assessment using the full log after collection."""
    frame = record["frame"]
    if not (start[1] < record["first"] <= frame and stop[1]+.100 <= frame
            and frame <= record["at"] <= frame+.025):
        return "映像遅延または停止確認不足"
    if not ack or ack.get("index") != index:
        return "押下照会なし"
    if not (record["at"] <= ack["send"] <= ack["back"] <= frame+.050):
        return "照会期限超過"
    if not (ack["held"] is True and ack["stop_us"] == event["stop_us"]
            and ack["stop_us"] <= ack["seen_us"] <= ack["reply_us"]
            and ack["stop_us"] <= ack["read_us"] <= ack["reply_us"]
            and ack["reply_us"] - ack["seen_us"] <= 40000
            and ack["reply_us"] < event["release_read_us"] and ack["back"] < release[0]):
        return "保持未確認または解放済み"
    return ""


def describe(rows, data, groups, bounds, valid=None):
    if (tuple(data["shadow_px"])!=PLAN or data["version"]!=2 or "targets_px" in data
            or tuple(groups)!=KEYS or len(rows)!=12):
        raise ValueError("D2の判定試験の形式が不正です。")
    observations, acks = data["observations"],data["acks"]
    if not set(observations) <= set(KEYS) or not set(acks) <= set(observations):
        raise ValueError("試行番号が不正です。")
    lines=["D2 追加補正の要否　試験番号だけをPiへ照会。追加出力なし。"]
    if "gate_test" in data:
        lines=["D2 追加補正の要否　方向候補の伝達と受理を検査。追加出力なし。"]
    startup = data["pi"].get("startup_errors",0)
    if startup:
        if (type(startup) is not int or not 1 <= startup <= 3 or startup != data["pi"]["idle_errors"]
                or data.get("gate_test") != 1 or data.get("gate_startup") != startup):
            raise ValueError("起動時のUSB異常の確認が不十分です。")
        lines.append(f"起動時のUSB待ち時間切れ{startup}件。セッション全体は保留。"
                     "1秒以上の連続成功を確認し、復帰後の伝達のみ集計。")
    errors, agree, trips, ages = [],0,[],[]
    for index,(key,target,row,event) in enumerate(zip(KEYS,PLAN,rows,data["pi"]["events"]),1):
        guess = observations.get(key)
        rebuilt = simulate(groups[key],target)
        if ((guess is None)!=(rebuilt is None) or
                (guess and any(guess[k]!=v for k,v in rebuilt.items()))):
            raise ValueError(f"{key} 保存済み判定と再計算が一致しません。")
        reason = row["reason"]
        if not reason:
            if event["end"]!="timeout" or event["count"] != (12 if event["trial"]>10 else 6):
                reason = "途中解除または件数未達"
            elif row["sync_half_ms"]>2 or data["pi"]["idle_errors"] != startup:
                reason = "時計の幅またはUSB異常"
            elif not guess:
                reason = "判定条件を満たさず"
            else:
                reason = check(guess,acks.get(key),event,bounds(data,event["stop_us"]),
                               bounds(data,event["write_us"]),bounds(data,event["release_read_us"]),index)
                if not reason:
                    ack = acks[key]
                    seen = bounds(data,ack["seen_us"])
                    queried = bounds(data,ack["read_us"])
                    replied = bounds(data,ack["reply_us"])
                    if (queried[1] < ack["send"] or replied[0] > ack["back"]
                            or ack["back"] - seen[0] > .050):
                        reason = "押下記録の時刻または鮮度が不確か"
        if reason:
            lines.append(f"{key} 保留  {reason}")
            continue
        ack=acks[key]
        end = row["endpoint_px"]*(1 if target>0 else -1)
        actual = classify(target-end)
        agree += actual == guess["decision"]
        if valid is not None and actual == guess["decision"]:
            valid.add(key)
        errors.append(abs(guess["x"]-end))
        trips.append(1000*(ack["back"]-ack["send"]))
        ages.append(1000*(ack["back"]-guess["frame"]))
        lines.append(f'{key} 目標 {target:+d}px  残差 {guess["residual"]:+.2f}px'
                     f'  判定 {guess["decision"]}  終点での判定 {actual}  照会往復 {trips[-1]:.2f}ms')
    n = len(errors)
    lines.append(f"照合有効 {n}/12  5px基準での一致 {agree}/{n}" if n else "有効0/12　判定保留")
    if n:
        lines.append(f"判定位置と終点の平均絶対差 {mean(errors):.2f}px  最大 {max(errors):.2f}px")
        lines.append(f"照会往復中央値 {median(trips):.2f}ms  映像受信から照会完了まで"
                     f" 中央値 {median(ages):.2f}ms  最大 {max(ages):.2f}ms")
    lines.append("追加補正は未実行。押下の最終確認と誤差の照合は収集後。Piの終了集計も確認。")
    return lines
