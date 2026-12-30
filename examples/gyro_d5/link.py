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
        if time.monotonic()-self.pending[2]>.100:
            raise TimeoutError("Piからの応答が途切れました。")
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
        if self.pending is None and time.monotonic()-self.probe[3]/1e9>20:
            self.calibrate()

    def grant(self,index,received,gz,*,clicked_at):
        """At most one outstanding message. Never resend a previous frame."""
        # An acknowledgment can arrive during this frame's optical flow.
        if self.pending is not None:
            self.poll()
        now = time.monotonic()
        if index!=self.index:
            self.stop_reason = "RELEASE"
        if (not 0<=now-received<=.035 or now-self.probe[3]/1e9>30
                or not self.probe[3]/1e9<=clicked_at<=received
                or type(gz) is not int or gz not in (-40,-20,0,20,40)):
            return "stop"
        if index!=self.index:
            if index<=self.index or self.pending is not None:
                return "stop"
            self.index,self.seq,self.phase = index,0,"wait"
            # Freeze this cutoff for every renewal of the same selection.
            self.clicked_at = clicked_at
            self.click_us = _click_bound(self.probe,clicked_at)
        elif clicked_at!=self.clicked_at:
            return "stop"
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
