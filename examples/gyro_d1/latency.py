"""D1 timing and D2 tabletop trials. Only explicit trim modes allow extra GZ reports."""
import argparse
import csv
from datetime import datetime
import json
import math
import queue
import os
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time

from clock_bounds import preflight, estimate
from latency_link import Link, command
from measure import ORDER, collect
from onset import detect
from review import read_groups


TRIALS = ORDER * 2
IDS = tuple(f"P{i:02d}" for i in range(1,13))
COLUMNS = ("id", "trial", "count", "pi_ms", "usb_to_capture_ms", "read_to_capture_ms",
           "sync_half_ms", "frame_interval_ms", "threshold_px", "first_px", "reason")


class Survey:
    """One owner of the SSH stream at a time. No network wait on the capture thread."""
    def __init__(self, link, clock=time.monotonic, gate=None, *, live_guard=None):
        self.live_guard = live_guard
        self.confirm = None
        self.gate, self.prime, self.forward = gate, {}, {}
        self.clock = clock
        self.requests = queue.Queue(maxsize=1)
        self.acks = {}
        self.link = link
        self.done = threading.Event()
        self.error = None
        self.middle = []
        self.worker = threading.Thread(target=self._run, daemon=True)

    def prepare(self, index):
        if self.gate and index in self.gate.PRIME:
            try:
                self.requests.put_nowait((index,None,None))
            except queue.Full:
                raise RuntimeError("事前通信が遅れています。") from None

    def request(self, index, frame, decision=None):
        try:
            self.requests.put_nowait((index,frame,decision))
        except queue.Full:
            raise RuntimeError("押下状態の照会が遅れています。") from None

    def _run(self):
        try:
            next_probe = time.monotonic()+3.
            while not self.done.is_set():
                try:
                    job = self.requests.get(timeout=max(0., next_probe-time.monotonic()))
                    if job is None:
                        return
                    index, frame, decision = job
                    key = IDS[index-1]
                    if frame is None:
                        self.prime[key] = self.link.probes(1)[0]
                        continue
                    sent = self.clock()
                    if 0 <= sent-frame <= .030:
                        ack = self.link.check_held(index)
                        self.acks[key] = dict(ack,send=sent,back=self.clock())
                        if self.gate:
                            msg = self.gate.forward(self.link,self.clock,index,frame,decision,self.acks[key],
                                                    live_guard=self.live_guard)
                            if msg is not None:
                                self.forward[key] = msg
                                if self.confirm is not None:
                                    self.confirm.follow(index,frame,decision,msg)
                    continue
                except queue.Empty:
                    pass
                next_probe = time.monotonic()+3.
                for _ in range(6):
                    if self.done.is_set():
                        return
                    self.middle.extend(self.link.probes(1))
        except Exception as exc:
            self.error = exc

    def check(self):
        if self.error is not None:
            raise RuntimeError("測定中に時計の通信が途切れました。") from self.error

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, exc, *args):
        self.done.set()
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        self.worker.join(timeout=3.)
        if exc is None:
            if self.worker.is_alive():
                raise TimeoutError("時刻照合の終了を確認できません。")
            self.check()


def bounds(data, ts):
    # Keep the full pre/post batches on opposite sides. An interim probe
    # overlapping the event cannot contribute as a complete bracketing pair.
    prior = [r for r in data["middle"] if r[2] < ts*1000]
    later = [r for r in data["middle"] if r[1] > ts*1000+1000]
    return estimate(data["before"]+prior, later+data["after"], ts)


def analyze(groups, width, data, cues):
    taps = data["version"] == 2
    events = data["pi"]["events"]
    if (tuple(groups)!=IDS or len(events)!=len(TRIALS) or data["version"] not in (1,2) or
            type(data["pi"]["idle_errors"]) is not int or data["pi"]["idle_errors"]<0):
        raise ValueError("水平試験とPiの件数または形式が一致しません。")
    # Require a coherent clock timeline even for an interim probe that spans an event.
    preflight(data["before"])
    preflight(data["after"])
    preflight(data["before"]+data["middle"]+data["after"])
    rows = []
    prev = 0
    for key, trial, event in zip(IDS,TRIALS,events):
        frames = groups[key]
        limit = 12 if trial > 10 else 6
        read, write, count = (event[k] for k in ("read_us","write_us","count"))
        if (type(event["trial"]) is not int or event["trial"]!=trial or
                any(type(i) is not int for i in (read,write,count)) or
                not prev < read <= write <= data["pi"]["last_us"] or not (1 if taps else 3)<=count<=limit):
            raise ValueError("Piの順番・件数・時刻に矛盾があります。")
        prev = write
        a,b = bounds(data, write)
        lo,hi = bounds(data, read)
        # No pairing on row number alone. Even with estimated clock uncertainty
        # the input must fit this cue, not the adjacent trial or the pre-roll.
        cue = min(frames, key=lambda f:abs(f.t))
        moment = cues[key]
        if (abs(cue.t)>.001 or not 0 <= moment-cue.received <= .21 or
                lo <= moment or b > moment+1.5 or
                b >= frames[-1].received):
            raise ValueError(f"{key} 押下と合図が合いません。番号のずれや早押しを確認してください。")
        if taps:
            from stop_timing import stop_row
            rows.append(stop_row(key,trial,event,frames,width,data,bounds,(a,b)))
            prev = event["release_us"]
            continue
        r = {"id":key, "trial":f"C{trial:02d}", "count":count, "pi_ms":(write-read)/1000,
             "sync_half_ms":max(b-a,hi-lo)*500, "reason":""}
        try:
            observation = detect(frames, width, trial)
            first = observation["received"]
            if first <= b:
                raise ValueError("USB書込と初動の順番が確定しません。")
            r.update(usb_to_capture_ms=(first-(a+b)/2)*1000,
                     read_to_capture_ms=(first-(lo+hi)/2)*1000,
                     frame_interval_ms=(first-observation["previous"])*1000,
                     threshold_px=observation["threshold"], first_px=observation["delta"])
        except ValueError as exc:
            r["reason"]=str(exc)
        rows.append(r)
    return rows


def summary(rows, data):
    good=[r for r in rows if not r["reason"]]
    lines=[f"D1 水平初動　映像とPiの時刻照合 {len(good)}/12回　Pi終了集計の確認前"]
    for r in rows:
        desc = r["reason"] or (f'USB→受信 {r["usb_to_capture_ms"]:.1f}ms'
                               f'　時計幅 ±{r["sync_half_ms"]:.2f}ms')
        lines.append(f'{r["id"]} {r["trial"]} {r["count"]}件　{desc}')
    lines.append(f'最短往復　開始前 {preflight(data["before"]):.2f}ms'
                 f'　終了後 {preflight(data["after"]):.2f}ms')
    if data["pi"]["idle_errors"]:
        lines.append(f'Piの初回前に書込異常等が{data["pi"]["idle_errors"]}件。セッション全体の合格は保留。')
    if len(good)>=8:
        for field, title in (("pi_ms","Pi読取→USB書込完了"),
                             ("usb_to_capture_ms","USB書込完了→Mac初動受信"),
                             ("read_to_capture_ms","Pi読取→Mac初動受信")):
            times=sorted(r[field] for r in good)
            p95=times[math.ceil(.95*len(times))-1]
            lines.append(f"{title}　中央値 {statistics.median(times):.2f}ms"
                         f"　p95 {p95:.2f}ms（少数標本のため最大値）")
        lines.append(f'時計の推定幅 最大±{max(r["sync_half_ms"] for r in good):.2f}ms'
                     f'　初動直前の映像受信間隔 中央値 {statistics.median(r["frame_interval_ms"] for r in good):.2f}ms')
    else:
        lines.append("有効な初動が8回未満のため集計は保留。")
    lines.append("初動受信はBU113の映像で背景移動が判定幅を超えた最初のフレームがMacに届いた時刻。"
                 "ゲーム・映像取得を含み、モニターの表示時刻は未計測。時計幅には映像の標本間隔を含めません。")
    return lines


def target_module(name="targets"):
    from importlib.util import spec_from_file_location, module_from_spec
    path = Path(__file__).resolve().parents[1] / "gyro_d2" / (name+".py")
    spec = spec_from_file_location("gyro_d2_"+name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(folder):
    groups,size=read_groups(folder/"frames.csv",IDS,key=str)
    if tuple(groups)!=IDS or any(groups[a][-1].received >= groups[b][0].received
                               or groups[a][-1].pts >= groups[b][0].pts for a,b in zip(IDS,IDS[1:])):
        raise ValueError("映像の試行順または時刻が不正です。")
    data = json.loads((folder/"timing.json").read_text(encoding="utf8"))
    # The visible prompt is after frame receipt. Check that time too; it
    # never supplies the start or end of the reported latency.
    cues = {}
    with (folder/"frames.csv").open(newline="",encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream,strict=True):
            t = float(r["cue_mono_s"])
            if not math.isfinite(t) or cues.setdefault(r["trial"],t)!=t:
                raise ValueError("合図の時刻が不正です。")
    if "startup_errors" in data["pi"] or "gate_startup" in data:
        n = data["pi"].get("startup_errors")
        if (type(n) is not int or not 1 <= n <= 3 or n != data["pi"]["idle_errors"]
                or type(data.get("gate_startup")) is not int or data["gate_startup"] != n
                or data.get("gate_test") != 1 or "shadow_px" not in data):
            raise ValueError("起動時のUSB異常の初回確認と終了集計が一致しません。")
    rows = analyze(groups,size[0],data,cues)
    if "trim_duo" in data:
        if "trim_pairs" not in data or "second" not in data:
            raise ValueError("連続微調整の形式が不正です。")
    elif "second" in data or any("second_write_us" in e or "second_read_us" in e
                                for e in data["pi"]["events"]):
        raise ValueError("専用試験以外で2件目が記録されています。")
    if ("trim_cross" in data or "trim_step_px" in data or "step_checks" in data) and "trim_pairs" not in data:
        raise ValueError("相対目標は比較試験に限定しています。")
    if "trim_pairs" in data and "trim_test" not in data:
        raise ValueError("微調整の比較試験形式が不正です。")
    if "trim_test" in data:
        if size != (1920,1080) or data.get("gate_test")!=1 or "targets_px" in data:
            raise ValueError("追加補正の記録形式を確認してください。")
        trim = target_module("trim")
        if "trim_duo" in data:
            return target_module("duo").score(rows,data,groups,bounds,target_module("shadow"),
                    target_module("gate"),trim,target_module("pairs"),target_module("cross"))
        if "trim_cross" in data:
            return target_module("cross").score(rows,data,groups,bounds,target_module("shadow"),
                                                target_module("gate"),trim,target_module("pairs"))
        if "trim_pairs" in data:
            return target_module("pairs").score(rows,data,groups,bounds,
                                                target_module("shadow"),target_module("gate"),trim)
        return trim.score(rows,data,groups,bounds,target_module("shadow"),target_module("gate"))
    if any("trim_stop_us" in e for e in data["pi"]["events"]):
        raise ValueError("追加補正の試験形式が一致しません。")
    if "shadow_px" in data:
        if size != (1920,1080):
            raise ValueError("D2の判定には1920×1080が必要です。")
        valid = set()
        lines = target_module("shadow").describe(rows,data,groups,bounds,valid)
        if "gate_test" in data:
            lines.extend(target_module("gate").describe(data,bounds,valid))
        return rows,lines
    if "targets_px" in data:
        if size != (1920,1080):
            raise ValueError("D2の距離比較には1920×1080が必要です。")
        return rows,target_module().describe(rows,data)
    if data["version"] == 2:
        from stop_timing import stop_summary
        return rows,stop_summary(rows,data)
    return rows,summary(rows,data)


def save(folder, data):
    with (folder/"timing.json").open("x",encoding="utf8") as f:
        json.dump(data,f,allow_nan=False)
    rows,lines=replay(folder)
    columns, name = COLUMNS, "latency.csv"
    if data["version"] == 2:
        from stop_timing import STOP_COLUMNS
        columns, name = STOP_COLUMNS, "stops.csv"
    if "trim_test" in data:
        columns, name = target_module("trim").COLUMNS, "trim.csv"
        if "trim_duo" in data:
            columns += target_module("duo").EXTRA
            name = "duo.csv"
        elif "trim_cross" in data:
            columns += target_module("cross").EXTRA
            name = "cross.csv"
        elif "trim_pairs" in data:
            columns += target_module("pairs").EXTRA
            name = "pairs.csv"
            if "trim_step_px" in data:
                columns += target_module("pairs").STEP_COLUMNS
                name = "step.csv"
    with (folder/name).open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (folder/"summary.txt").open("x",encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")
    return lines


def capture(link, folder, camera, tracker, tell, clock=time.monotonic, *,
            taps=False, require_clean=False, targets=False, shadow=False, gate_test=False, trim_test=False,
            trim_pairs=False, trim_step=False, trim_cross=False, trim_duo=False):
    if sum((trim_pairs,trim_test,trim_step,trim_cross,trim_duo))>1:
        raise ValueError("微調整と比較試験は同時指定できません。")
    cross = target_module("cross") if trim_cross else None
    duo = target_module("duo") if trim_duo else None
    trim_step = trim_step or trim_cross or trim_duo
    trim_pairs = trim_pairs or trim_step
    paired = target_module("pairs") if trim_pairs else None
    enabled = paired.STEP_ACTIVE if trim_step else paired.ACTIVE if paired else ()
    offsets = paired.OFFSETS if trim_step else None
    if cross:
        enabled,offsets=cross.ACTIVE,cross.OFFSETS
    if duo:
        enabled,offsets=duo.ACTIVE,duo.OFFSETS
    step_checks = {}
    trim_test = trim_pairs or trim_test
    if trim_test and (gate_test or shadow or targets or taps):
        raise ValueError("追加補正は専用試験のみです。")
    gate_test = gate_test or trim_test
    gate = target_module("gate") if gate_test else None
    shadow = shadow or gate_test
    if sum((taps,targets,shadow))>1:
        raise ValueError("短押しと距離比較は同時に使用できません。")
    plan = target_module() if targets or shadow else None
    model = target_module("shadow") if shadow else None
    strict_start = require_clean
    if targets or shadow:
        require_clean = True
    stops = taps or targets or shadow
    if trim_duo:
        first = link.snapshot(True,taps=True,gate=True,trim=True,duo=True)
    elif trim_test:
        first = link.snapshot(True,taps=True,gate=True,trim=True)
    elif gate_test:
        first = link.snapshot(True,taps=True,gate=True)
    else:
        first = link.snapshot(True,taps=True) if stops else link.snapshot(True)
    startup = first.get("startup_errors",0)
    if "startup_errors" in first and (not gate_test or type(startup) is not int
            or not 1 <= startup <= 3 or startup != first["idle_errors"]):
        raise ValueError("Piの起動時のUSB復帰記録を確認できません。")
    if startup and not strict_start:
        tell(f"[D2] 起動時のUSB待ち時間切れ{startup}件。1秒以上の連続成功を確認。"
             "復帰後の試験を開始します。起動時の失敗は記録に残します。")
    elif first["idle_errors"]:
        warning = f'Piの開始前にUSB書込失敗が{first["idle_errors"]}件。セッション全体は保留。'
        if gate_test and not startup:
            warning += " 起動直後の復帰を確認できません。Piも更新し、1/6の案内を待ってください。"
        if require_clean:
            raise ValueError(warning + " 映像取得と合図を中止しました。十字キーを押さず、"
                             "PiでCtrl+C後に終了集計を確認し、再測定時はMacとPiの試験を新規起動してください。")
        tell("[D1] 注意　" + warning + " 診断用に測定を続けます。")
    before = link.probes()
    preflight(before)
    if first["last_us"]*1000 >= before[0][1]:
        raise ValueError("Piのログ時刻が時計照合より新しくなっています。")
    # Fail closed if the stream, observer or survey has stopped while waiting for SSH.
    def live_guard(index,frame,direction):
        # Controls face the same freshness checks in the local calibration.
        # The final permission check always prevents sending on controls.
        if paired and not trim_step and index not in enabled:
            return False
        ready = (not survey.done.is_set() and survey.error is None and
                 observer.allows(index,frame,direction) and source.trim_ready(frame,clock()))
        if trim_step:
            at=clock()
            ready=ready and frame<=at<=frame+.049
            step_checks[IDS[index-1]]=dict(ok=ready,time=at)
        return ready and (not paired or index in enabled)
    with Survey(link,clock,gate,live_guard=live_guard if trim_test else None) as survey, camera as source:
        distances = paired.PLAN if paired else model.PLAN if shadow else plan.PLAN if targets else None
        if trim_step:
            distances = paired.REFERENCE
        observer = model.Watch(survey,clock,distances,offsets=offsets) if shadow else None
        if duo:
            survey.confirm=duo.Confirm(observer,source,survey)
        class Guard:
            @property
            def dropped(self):
                return source.dropped

            def read(self,timeout):
                survey.check()
                return source.read(timeout=timeout)

        def make_tracker(image):
            if (targets or shadow) and image.shape != (1080,1920):
                raise ValueError("D2の距離比較には1920×1080が必要です。")
            return tracker(image)

        cue_index = 0
        def prompt(msg):
            nonlocal cue_index
            # There is only one actionable cue per button edge.
            if msg.endswith("  待機"):
                if trim_step and cue_index==0:
                    tell("[D2] まもなく最初の緑です。まだ押さずに待機。")
                return
            if "▶" in msg:
                action = "十字キー右を軽く1回、すぐ離す" if taps else "十字キー右を押し続ける"
                if targets or shadow:
                    if trim_step:
                        action += "　静止位置から " + plan.label(offsets[cue_index])
                    else:
                        action += "　目標 " + plan.label(distances[cue_index])
                    cue_index += 1
                    if gate_test and not trim_test:
                        survey.prepare(cue_index)
                msg=msg.replace("十字キー右を1回、約0.4秒で離す", action)
            elif msg.strip()=="離して待機":
                if taps:
                    return
                msg="\033[1;33m  ■ 離す　そのまま待機\033[0m"
            tell(msg)
        try:
            collect(Guard(),folder,make_tracker,prompt,clock,IDS,str,lambda *args:None,
                    observe=survey.confirm.observe if duo else observer)
        finally:
            if trim_test:
                observer.disarm()
    tell("12回終了。十字キーを離したままPiを終了せず、時刻照合を待ってください。")
    after = link.probes()
    result = link.snapshot(False)
    if result["last_us"]<=first["last_us"]:
        raise ValueError("Piのログが更新されていません。")
    if result["idle_errors"] < first["idle_errors"]:
        raise ValueError("PiのUSB書込失敗件数が開始時より減っています。ログを確認してください。")
    data = dict(version=2 if stops else 1,before=before,middle=survey.middle,after=after,pi=result)
    if targets:
        data["targets_px"] = list(plan.PLAN)
    if shadow:
        data.update(shadow_px=list(distances),observations=observer.decisions,acks=survey.acks)
    if gate_test:
        if (result["idle_errors"] != first["idle_errors"]
                or result.get("startup_errors") != first.get("startup_errors")):
            raise ValueError("試験開始後のUSB異常または復帰記録の不一致があり、判定を中止しました。")
        data.update(gate_test=1,prime=survey.prime,forward=survey.forward)
        if startup:
            data["gate_startup"] = startup
        if trim_test:
            data["trim_test"] = 1
            if paired:
                data["trim_pairs"] = list(enabled)
                if trim_step:
                    data.update(trim_step_px=list(offsets),step_checks=step_checks)
                    if trim_cross:
                        data["trim_cross"]=1
                    if duo:
                        data.update(trim_duo=list(duo.TWO),second=survey.confirm.sent)
    return save(folder,data)


def main():
    parser=argparse.ArgumentParser(description="D1 水平12回のUSB書込からBU113受信までの遅延")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live",action="store_true")
    mode.add_argument("--check",action="store_true",help="SSH時刻往復のみ。ログとカメラは開かない")
    mode.add_argument("--replay",type=Path)
    parser.add_argument("--ssh",metavar="USER@HOST")
    style=parser.add_mutually_exclusive_group()
    style.add_argument("--trim-duo",action="store_true",help="試し撃ち限定。専用Pi版で水平微調整1件と最大2件を比較")
    style.add_argument("--trim-cross",action="store_true",help="試し撃ち限定。12回すべてで順方向または逆方向に1件まで追加を許可")
    style.add_argument("--trim-step",action="store_true",help="試し撃ち限定。初回静止位置から±10pxの対比較、追加はGZ±60の1レポートまで")
    style.add_argument("--trim-pairs",action="store_true",help="試し撃ち限定。6組の対比較、片方で最大1レポートの追加を許可")
    style.add_argument("--trim-test",action="store_true",help="D2 試し撃ちのみ。保持中にGZ絶対値60を最大1レポート追加")
    style.add_argument("--gate-test",action="store_true",help="D2 判定をPiに渡して受理を記録。追加操作なし")
    style.add_argument("--shadow",action="store_true",help="D2 補正要否と押下を照合、追加操作なし")
    style.add_argument("--targets",action="store_true",help="D2 水平の単発距離比較、開始時USB失敗で中止")
    style.add_argument("--tap",action="store_true",help="短く押して離す試験。解除と時間上限を別集計")
    parser.add_argument("--require-clean",action="store_true",
                        help="開始時のPiログにUSB書込失敗があれば映像取得と合図の前に停止")
    args=parser.parse_args()
    if args.require_clean and not args.live:
        parser.error("--require-clean は --live でのみ指定できます。")
    if args.trim_duo and not args.live:
        parser.error("--trim-duo は --live でのみ指定できます。")
    if args.trim_cross and not args.live:
        parser.error("--trim-cross は --live でのみ指定できます。")
    if args.trim_step and not args.live:
        parser.error("--trim-step は --live でのみ指定できます。")
    if args.trim_pairs and not args.live:
        parser.error("--trim-pairs は --live でのみ指定できます。")
    if args.trim_test and not args.live:
        parser.error("--trim-test は --live でのみ指定できます。")
    if args.gate_test and not args.live:
        parser.error("--gate-test は --live でのみ指定できます。")
    if args.shadow and not args.live:
        parser.error("--shadow は --live でのみ指定できます。")
    if args.targets and not args.live:
        parser.error("--targets は --live でのみ指定できます。再集計は自動判別します。")
    if args.tap and not args.live:
        parser.error("--tap は --live でのみ指定できます。再集計は自動判別します。")
    if args.replay:
        if args.ssh:
            parser.error("再集計は接続先を指定せずに実行します。")
        print(*replay(args.replay)[1],sep="\n")
        return
    if not args.ssh:
        parser.error("--ssh でいつもの接続先を指定してください。")
    if args.trim_test or args.trim_pairs or args.trim_step or args.trim_cross:
        print("[D2] 試し撃ち・感度＋4専用。水平移動後、十字右を保持中に限りGZ±60を最大1レポート実際に追加します。")
    if args.trim_duo:
        print("[D2] 試し撃ち・感度＋4専用。押下中の水平微調整をGZ±60で1件または最大2件追加。")
    if args.gate_test:
        print("[D2] 試し撃ち専用。Piに方向候補と期限を送ります。追加の操作は出しません。")
    print("[D1] SSHで時刻を確認します。Piの時計と設定は変更しません。")
    with Link(command(args.ssh)) as link:
        print(f"[D1] SSH時刻照合OK　最短往復 {preflight(link.probes()):.2f}ms")
        if args.check:
            return
        import cv2
        from adaptive import AdaptiveTracker
        from capture import LiveCapture
        cv2.setNumThreads(2)
        if args.trim_test or args.trim_pairs or args.trim_step or args.trim_cross:
            print("[D2] Piで --trim-test を起動。平置きで「水平6回。次は 1/6」の案内を待ちます。")
        elif args.trim_duo:
            print("[D2] Piで専用の --trim-duo を起動。平置きで2秒静置し「次は 1/6」を確認。")
        elif args.gate_test:
            print("[D2] Piで更新版 --gate-test を新規起動。平置きで「水平6回。次は 1/6」が出るまで待ちます。")
        else:
            print("Piで --horizontal を新規起動。2秒静置し「水平6回。次は 1/6」を待ちます。")
        if args.trim_cross:
            print("[D2] 初回と同じ向き・逆向きを各6回。12回とも追加対象。手順は全て十字右です。")
        if args.trim_step:
            print("[D2] 初回移動が止まった位置から左右10pxの仮目標。6組で追加あり・なしを比較します。")
        if args.trim_pairs:
            print("[D2] 2周とも左右37・52・68px。各組1回だけ微調整を許可。両方とも操作は同じです。")
        if args.shadow:
            print("[D2] 感度＋4、1920×1080。2周目は判定用の目標だけ変更。追加補正は出しません。")
        if args.targets:
            print("[D2] 1920×1080・感度＋4。左右30・45・60px。目標に関係なく十字キー右のみ操作。")
        if args.tap:
            print("緑の合図で十字キー右を軽く1回、すぐに離す。黄色は出ません。6回を2周、計12回。")
        else:
            print("Macの緑で十字キー右を押し、黄で離す。Piの6回を2周。合計12回。")
        print("途中で押し直さず、異常時はすぐ離して両方でCtrl+C。")
        input("試し撃ち・平置きでMacのReturnを押してください。")
        root=Path.home()/"pbm-gyro-logs"
        root.mkdir(mode=0o700,exist_ok=True)
        folder=Path(tempfile.mkdtemp(prefix=datetime.now().strftime("d1-latency-%Y%m%d-%H%M%S-"),dir=root))
        print("[D1] 数値の保存先",folder)
        lines=capture(link,folder,LiveCapture(),AdaptiveTracker,lambda s: print(s,flush=True),
                      taps=args.tap,require_clean=args.require_clean,targets=args.targets,shadow=args.shadow,
                      gate_test=args.gate_test,trim_test=args.trim_test,trim_pairs=args.trim_pairs,
                      trim_step=args.trim_step,trim_cross=args.trim_cross,trim_duo=args.trim_duo)
    print(*lines,sep="\n")
    print("時刻照合終了。十字キーを離してPiでCtrl+C、終了集計を確認してください。")


if __name__=="__main__":
    os.umask(0o077)
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        sys.exit("\n[D1] 中止。十字キーを離し、Piで試験中ならCtrl+C。")
    except (RuntimeError,OSError,ImportError,ValueError,KeyError,TypeError,csv.Error) as exc:
        sys.exit(f"[D1] 保留。{exc}\n十字キーを離し、Piで試験中ならCtrl+C。")
