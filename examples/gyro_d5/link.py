"""One foreground SSH connection. No queued commands or background refresh."""
import json
import os
from pathlib import Path
import shlex
import time

import clock_bounds
import latency_link
import pi_times
from point_link import _deadline, _lease_probe


def worker_source():
    # Send fixed local source only. The Pi worker cannot start a PBM session.
    source = Path(__file__).with_name("relay.py").read_text(encoding="utf-8")
    return (Path(pi_times.__file__).read_text(encoding="utf-8")+"\n"+
            source.replace("import pi_times as pi","pi = sys.modules[__name__]")+"\nserve()\n")


def _click_bound(probe,clicked_at):
    # The Pi sent this reply before the Mac received it. Advance the Pi
    # lower bound with the same drift and rounding margins as _deadline,
    # but do not add a 50 ms lease to the click time.
    _,_,pi_sent,mac_received = probe
    elapsed = clicked_at-mac_received/1e9
    return int(pi_sent/1000+elapsed*999750)-4


class FollowLink:
    def __init__(self,host):
        command = latency_link.command(host)
        command[-1] = "python3 -I -B -u -c "+shlex.quote(worker_source())
        self.link = latency_link.Link(command)
        self.pending = None
        self.buffer = b""
        self.probe = None
        self.index = self.seq = 0
        self.phase = "wait"
        self.stop_reason = "RELEASE"
        self.clicked_at = self.click_us = None
        self.hint_seq = 0
        self.hint_sent = self.hint = None
        self.hint_blocked = False
        self.resume_after = None

    def __enter__(self):
        self.link.__enter__()
        try:
            self.calibrate()
            return self
        except BaseException:
            self.link.__exit__(None,None,None)
            raise

    def __exit__(self,*args):
        self.link.__exit__(*args)

    def calibrate(self):
        rows = self.link.probes(8)
        self.rtt = clock_bounds.preflight(rows)
        self.bound = self.probe = min(rows,key=lambda row: row[3]-row[0])

    def attach(self):
        self.calibrate()
        p = self.link.process
        p.stdin.write(b"ATTACH\n")
        if self.link.receive(5)!={"attached":1}:
            raise ValueError("D5試験の接続を確認できません。")
        os.set_blocking(p.stdin.fileno(),False)
        os.set_blocking(p.stdout.fileno(),False)

    def poll(self):
        p = self.link.process
        if p.poll() is not None:
            raise RuntimeError("Piとの接続が切れました。")
        if self.pending is None:
            return
        late = time.monotonic()-self.pending[2]>.100
        if late:
            if self.pending[0]!=0:
                raise TimeoutError("Piからの補正許可の応答が途切れました。")
            # A HINT is read-only. Keep its ID and partial bytes until the
            # line is validated, without retries or blocking the video loop.
            self.hint = None
            self.hint_blocked = True
        data = p.stdout.read(2048)
        if data is None:
            return
        self.buffer += data
        if not data or len(self.buffer)>2048:
            raise RuntimeError("Piの応答が不正です。")
        if b"\n" not in self.buffer:
            return
        result = json.loads(self.buffer)
        self.buffer = b""
        if isinstance(result,dict) and "error" in result:
            raise ValueError(str(result["error"])[:180])
        if self.pending[0]==0:
            # A read-only hint is never an acknowledgment. Do not change
            # the clock bound, phase, click, sequence or USB permission.
            if (not isinstance(result,list) or len(result)!=3 or result[0]!="HINT"
                    or type(result[1]) is not int or result[1]!=self.pending[1]
                    or result[2] not in (None,"WAIT","READY","RELEASE")):
                raise ValueError("Piの先押し表示の応答が不正です。")
            self.hint = None if late else (self.pending[2],result[2])
            if self.hint_blocked and not late and result[2] is not None:
                # A subsequent timely sample restores the prompt, but an
                # image displayed before recovery can never start a lease.
                self.resume_after = time.monotonic()
                self.hint_blocked = False
            self.pending = None
            return
        if (not isinstance(result,list) or len(result) not in (4,5)
                or (len(result)==5 and (result[2]!="stop" or self.seq!=1
                    or result[4] not in ("WAIT LAG","HOLD FIRST","PRESS AGAIN","TIMING")))
                or result[:2]!=list(self.pending[:2])
                or result[2] not in ("wait","hold","stop")
                or (self.seq==1 and result[2]=="hold")
                or (self.phase=="hold" and result[2]=="wait")):
            raise ValueError("Piの試行番号または状態が不正です。")
        self.bound = _lease_probe(self.probe,self.bound,result[3],time.monotonic_ns())
        self.phase = result[2]
        self.stop_reason = result[4] if len(result)==5 else "RELEASE"
        self.pending = None

    def idle(self):
        # Recalibrate only while waiting for a new manual selection.
        if self.pending is not None:
            return
        now = time.monotonic()
        if now-self.probe[3]/1e9>20:
            self.calibrate()
            return
        if self.hint_sent is not None and now-self.hint_sent<.100:
            return
        self.hint_seq += 1
        line = f"HINT {self.hint_seq}\n".encode("ascii")
        if os.write(self.link.process.stdin.fileno(),line)!=len(line):
            raise RuntimeError("Piの先押し状態を確認できません。")
        # Zero is reserved for UI requests. Real selections start at one.
        self.pending = 0,self.hint_seq,now
        self.hint_sent = now

    def hold_hint(self):
        """Display only. Include transit time in the age of the sample."""
        if self.hint_blocked:
            return "SYNC"
        if self.hint is not None and 0<=time.monotonic()-self.hint[0]<=.150:
            return self.hint[1]
        return None

    def grant(self,index,received,gz,*,clicked_at):
        """At most one outstanding message. Never resend a previous frame."""
        # An acknowledgment can arrive during this frame's optical flow.
        if self.pending is not None:
            self.poll()
        now = time.monotonic()
        self.hint = None
        if self.hint_blocked or (self.resume_after is not None and clicked_at<=self.resume_after):
            self.stop_reason = "PI WAIT"
            return "stop"
        if index!=self.index:
            self.stop_reason = "RELEASE"
        if (not 0<=now-received<=.035 or now-self.probe[3]/1e9>30
                or not self.probe[3]/1e9<=clicked_at<=received
                or type(gz) is not int or gz not in (-60,-40,-20,0,20,40,60)):
            return "stop"
        if index!=self.index:
            if index<=self.index or (self.pending is not None and self.pending[0]!=0):
                return "stop"
            self.index,self.seq,self.phase = index,0,"wait"
            # Freeze this cutoff for every renewal of the same selection.
            self.clicked_at = clicked_at
            self.click_us = _click_bound(self.probe,clicked_at)
        elif clicked_at!=self.clicked_at:
            return "stop"
        if self.pending is not None and self.pending[0]==0:
            # Keep the click cutoff, never queue this frame. Wait for the
            # next fresh observation and run all grant checks again.
            return "wait" if self.seq==0 else "stop"
        if self.pending is not None or self.phase=="stop":
            return self.phase
        self.seq += 1
        deadline = _deadline(self.bound,received)
        # Only the USB acknowledgment of a zero start enables movement.
        delta = gz if self.phase=="hold" else 0
        line = f"F2 {index} {self.seq} {deadline} {self.click_us} {delta}\n".encode("ascii")
        if os.write(self.link.process.stdin.fileno(),line)!=len(line):
            raise RuntimeError("Piへの指令を送れません。")
        self.pending = index,self.seq,now
        return self.phase
