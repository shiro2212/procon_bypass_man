"""One foreground SSH connection. TRIMS and DUOS use distinct opt-in endpoints."""
import json
import os
from pathlib import Path
import re
import select
import shlex
import subprocess
import time

if __package__:
    from .pi_times import DUO_DIR, DUO_TWO
else:
    from pi_times import DUO_DIR, DUO_TWO


TRIM_REASONS = ("queued", "no_ticket", "duplicate", "expired", "invalid_log",
                "pending_log", "not_held", "pipe_invalid", "pipe_write")


# Fixed operations only. Pin a single read-only stream on BEGIN. A CLOCK
# exchange never opens the log. No files are created on the remote machine.
WORKER = r"""
import json
import sys
import time

def snapshot(log, initial):
    t = time.monotonic_ns()//1000
    result = extract(log, initial=initial, stops=stops, cursor=cursor if initial else None,
                     gate=pipe is not None, trim=trim, duo=duo,
                     gate_cutoff=cursor.initial_sequence if pipe is not None and not initial else None)
    if not initial and pipe is not None:
        pipe.verify_markers(result["events"])
    if not t-300000 <= result["last_us"] <= time.monotonic_ns()//1000:
        raise ValueError("Piのログが古いか更新停止中です。水平試験を先に起動してください。")
    return result

def send(value):
    print(json.dumps(value, ensure_ascii=True, separators=(",",":")), flush=True)

stream = None
cursor = None
pipe = None
stops = False
trim = False
duo = False
send({"ready":1})
for prompt in sys.stdin.buffer:
    received = time.monotonic_ns()
    try:
        if prompt == b"CLOCK\n":
            if duo:
                pipe.second_ticket = None
            send([received, time.monotonic_ns()])
        elif prompt in (b"BEGIN\n",b"TAPS\n",b"GATES\n",b"TRIMS\n",b"DUOS\n") and stream is None:
            stops = prompt != b"BEGIN\n"
            duo = prompt == b"DUOS\n"
            trim = duo or prompt == b"TRIMS\n"
            if duo:
                stream, pipe = open_current(gate=True,trim=True,duo=True)
            elif trim:
                stream, pipe = open_current(gate=True,trim=True)
            elif prompt == b"GATES\n":
                stream, pipe = open_current(gate=True)
            else:
                stream = open_current()
            if stops:
                cursor = HeldReader(stream,gate=pipe is not None,trim=trim,duo=duo)
            send(snapshot(stream, True))
        elif cursor is not None and re.fullmatch(rb"HELD ([1-9]|1[0-2])\n", prompt):
            result = cursor.check(int(prompt[5:]), received//1000, lambda: time.monotonic_ns()//1000)
            if pipe is not None:
                pipe.observe(result)
            send(result)
        elif pipe is not None and re.fullmatch(
                (rb"(FIRST|SECOND) " if duo else b"TRIM " if trim else b"GATE ")+
                rb"([1-9]|1[0-2]) [RL] [1-9][0-9]{0,18}\n", prompt):
            operation, index, direction, expiry = prompt.split()
            write = pipe.second if operation == b"SECOND" else pipe.forward
            send(write(cursor,int(index),direction.decode("ascii"),int(expiry),
                       received//1000,lambda: time.monotonic_ns()//1000))
        elif prompt == b"END\n" and stream is not None:
            send(snapshot(stream, False))
            break
        else:
            break
    except (ValueError, OSError) as exc:
        send({"error": str(exc) if type(exc) is ValueError else "Piのログを読み取れません。"})
        break
if pipe is not None:
    pipe.close()
if stream is not None:
    stream.close()
"""


def command(login, batch=False):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*", login):
        raise ValueError("接続先は user@host の形式で指定してください。")
    source = Path(__file__).with_name("pi_times.py").read_text(encoding="utf-8")
    # No shell on the Mac. Quoted, project-local source only for the Pi.
    remote = "python3 -I -B -u -c " + shlex.quote(source+"\n"+WORKER)
    opts = ["-T", "-oClearAllForwardings=yes", "-oForwardAgent=no", "-oForwardX11=no",
            "-oStrictHostKeyChecking=yes", "-oUpdateHostKeys=no", "-oConnectTimeout=8",
            "-oNumberOfPasswordPrompts=1", "-oServerAliveInterval=5", "-oServerAliveCountMax=2"]
    if batch:
        opts.append("-oBatchMode=yes")
    return ["ssh", *opts, "--", login, remote]


class Link:
    def __init__(self, argv):
        self.argv = argv
        self._taps = False
        self._gate = False
        self._trim = False
        self._duo = False
        self._second = None
        self._ticket = None
        self._attempted = set()

    def __enter__(self):
        self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        try:
            if self.receive(75) != {"ready":1}:
                raise ValueError("Piの時刻測定を開始できません。")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        p = self.process
        p.stdin.close()
        p.stdout.close()
        try:
            p.wait(timeout=1.)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def receive(self, timeout):
        limit = time.monotonic()+timeout
        packet = bytearray()
        while len(packet) < 8192:
            left = limit-time.monotonic()
            if left <= 0 or not select.select([self.process.stdout], [], [], left)[0]:
                raise TimeoutError("Piとの時刻照合がタイムアウトしました。")
            part = os.read(self.process.stdout.fileno(),8192-len(packet))
            if not part:
                raise RuntimeError("PiとのSSH接続が終了しました。接続先とPython 3.7以上の環境を確認してください。")
            packet.extend(part)
            if b"\n" in part:
                break
        if not packet.endswith(b"\n") or packet.count(b"\n") != 1:
            raise ValueError("Piの応答の長さまたは形式が不正です。")
        value = json.loads(packet)
        if isinstance(value,dict) and "error" in value:
            raise ValueError("Pi側の検査で停止。"+str(value["error"])[:180])
        return value

    def snapshot(self, initial, *, taps=False, gate=False, trim=False, duo=False):
        if (type(gate) is not bool or (gate and (initial is not True or taps is not True))
                or type(trim) is not bool or (trim and not gate)
                or type(duo) is not bool or (duo and not trim)):
            raise ValueError("試験用パイプは開始時にのみ指定できます。")
        gate_session = gate if initial else self._gate
        trim_session = trim if initial else self._trim
        duo_session = duo if initial else self._duo
        self._gate = False
        self._trim = False
        self._duo = False
        self._second = None
        self._ticket = None
        self._taps = False
        begin = b"DUOS\n" if duo else b"TRIMS\n" if trim else b"GATES\n" if gate else b"TAPS\n" if taps else b"BEGIN\n"
        self.process.stdin.write(begin if initial else b"END\n")
        data = self.receive(12)
        fields = {"events","idle_errors","last_us"}
        if gate_session and isinstance(data,dict) and "startup_errors" in data:
            n = data["startup_errors"]
            if type(n) is not int or not 1 <= n <= 3 or n != data.get("idle_errors"):
                raise ValueError("Piの起動時のUSB復帰記録に矛盾があります。")
            fields.add("startup_errors")
        if (not isinstance(data,dict) or set(data)!=fields
                or not isinstance(data["events"],list) or len(data["events"])!=(0 if initial else 12)
                or any(type(data[k]) is not int or data[k]<0 for k in ("last_us","idle_errors"))):
            raise ValueError("Piの試行件数または集計が不正です。")
        for index,event in enumerate(data["events"],1):
            if not isinstance(event,dict):
                raise ValueError("Piの試行形式が不正です。")
            if "second_read_us" in event or "second_write_us" in event:
                if (not duo_session or index not in DUO_TWO or "gate_dir" not in event
                        or any(type(event.get(k)) is not int for k in
                               ("gate_write_us","second_read_us","second_write_us","trim_stop_us"))
                        or not event["gate_write_us"]<event["second_read_us"]
                        <=event["second_write_us"]<event["trim_stop_us"]):
                    raise ValueError("2件目の書込記録が不正です。")
            if "gate_dir" in event or "trim_stop_us" in event:
                if (not gate_session or "gate_dir" not in event or
                        (duo_session and event["gate_dir"]!=DUO_DIR[index-1]) or
                        ("trim_stop_us" in event) != trim_session):
                    raise ValueError("伝達試験と追加補正試験のログが混在しています。")
        self._taps = initial and taps
        self._gate = gate
        self._trim = trim
        self._duo = duo
        self._attempted.clear()
        return data

    def check_held(self, index):
        """Read the state of an existing press. No controller output."""
        self._ticket = self._second = None
        if not self._taps or type(index) is not int or not 1 <= index <= 12:
            raise ValueError("押下照合には開始済みの短押し形式と試行番号1〜12が必要です。")
        self.process.stdin.write(b"HELD %d\n" % index)
        data = self.receive(2)
        times = ("seen_us","stop_us","read_us","reply_us")
        if (not isinstance(data,dict) or set(data)!={"index","held",*times}
                or type(data["index"]) is not int or data["index"] != index
                or type(data["held"]) is not bool
                or any(type(data[k]) is not int or not 0 <= data[k] < 2**63 for k in times)
                or not 0 < data["read_us"] <= data["reply_us"]
                or (not data["held"] and data["stop_us"] != 0)
                or (data["held"] and
                    (not 0 < data["stop_us"] <= data["seen_us"] <= data["reply_us"]
                     or data["reply_us"] - data["seen_us"] > 40000))):
            raise ValueError("Piの押下照合の応答が不正です。")
        if self._gate and data["held"]:
            self._ticket = index
        return data

    def gate(self, index, direction, expiry_us):
        """One non-retried dry-run marker following an affirmative HELD."""
        return self._forward(index,direction,expiry_us,trim=False)

    def trim(self, index, direction, expiry_us):
        """Request the first trim following a held-button confirmation."""
        return self._forward(index,direction,expiry_us,trim=True)

    def second(self, index, direction, expiry_us):
        """One optional consecutive report, using the original deadline."""
        return self._forward(index,direction,expiry_us,trim=True,second=True)

    def _forward(self,index,direction,expiry_us,*,trim,second=False):
        ticket, grant = self._ticket, self._second
        self._ticket = self._second = None
        if (not self._gate or trim != self._trim or type(index) is not int or
                not 1 <= index <= 12 or type(direction) is not str or
                direction not in ("R","L") or type(expiry_us) is not int
                or not 0 < expiry_us < 2**63 or (self._duo and direction!=DUO_DIR[index-1])):
            raise ValueError("試験番号、押下照合、方向または期限が不正です。")
        if second:
            if (not self._duo or index not in DUO_TWO or grant!=(index,direction,expiry_us)):
                raise ValueError("2件目の試行番号、方向または期限が一致しません。")
            verb = "SECOND"
        else:
            if ticket!=index or index in self._attempted:
                raise ValueError("押下照合なしまたは重複した試行です。")
            self._attempted.add(index)
            verb = "FIRST" if self._duo else "TRIM" if trim else "GATE"
        self.process.stdin.write(f"{verb} {index} {direction} {expiry_us}\n".encode("ascii"))
        data = self.receive(2)
        keys = {"index","queued","read_us","reply_us"}
        if trim and isinstance(data,dict) and "reason" in data:
            keys.add("reason")
        if (not isinstance(data,dict) or set(data)!=keys
                or type(data["index"]) is not int or data["index"]!=index
                or type(data["queued"]) is not bool
                or ("reason" in keys and (data["reason"] not in TRIM_REASONS
                    or (data["reason"]=="queued")!=data["queued"]))
                or any(type(data[k]) is not int for k in ("read_us","reply_us"))
                or not 0 < data["read_us"] <= data["reply_us"] < 2**63
                or (data["queued"] and not 0 < expiry_us-data["read_us"] <= 50000)):
            raise ValueError("試験用パイプの応答が不正です。")
        if self._duo and not second and index in DUO_TWO and data["queued"]:
            self._second = (index,direction,expiry_us)
        return data

    def probes(self, count=24):
        self._second = None
        rows = []
        for _ in range(count):
            start = time.monotonic_ns()
            self.process.stdin.write(b"CLOCK\n")
            reply = self.receive(2)
            end = time.monotonic_ns()
            if not isinstance(reply,list) or len(reply)!=2:
                raise ValueError("Piの時刻応答が不正です。")
            rows.append((start,*reply,end))
        return rows
