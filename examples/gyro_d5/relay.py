"""D5 unprivileged Pi relay. CLOCK, ATTACH, read-only HINT and bounded horizontal leases."""
import fcntl
import json
import os
from pathlib import Path
import re
import select
import sys
import time

import pi_times as pi


def now_us():
    return time.monotonic_ns()//1000


class FollowPipe(pi.GatePipe):
    def __init__(self, stream, root):
        self.stream = stream
        self.fd = None
        self.directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            identity = os.fstat(stream.fileno())
            self.name, = [n for n in os.listdir(self.directory)
                          if re.fullmatch(r"d0-[a-zA-Z0-9]{8}", n)
                          and os.path.samestat(identity, os.stat(n, dir_fd=self.directory,
                                                                 follow_symlinks=False))]
            self.endpoint = self.name + ".follow"
            before = self._fifo()
            self.fd = os.open(self.endpoint, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                              dir_fd=self.directory)
            self._verify(before)
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.close()
            raise


class Relay:
    """Observe actual USB reports. Never infer a press from a successful FIFO write."""
    def __init__(self, pipe, clock=now_us):
        self.pipe, self.clock = pipe, clock
        self.offset = self.last = self.count = self.idle = 0
        self.index = self.seq = self.expiry = 0
        self.last_read = self.press = self.used = self.click = 0
        self.wait_edge = self.fresh_at = 0
        self.down = False
        self.state = "wait"
        self.sent = {}
        self.session = None
        self.last_event = "-"
        # _snapshot fixes its end position before parsing. On the Pi even
        # a healthy log can take longer to validate than one 50 ms lease.
        self.scan(initial=True)
        self.wait_idle()

    def wait_idle(self):
        """Catch up without skipping any reports, issuing commands or changing TTL."""
        limit = time.monotonic()+2
        while True:
            self.scan(initial=True)
            age = self.clock()-self.last
            pi._need(age>=0,"Piの入力時刻が現在時刻より先です。")
            if self.idle>=25 and age<=50000:
                return
            if time.monotonic()>=limit:
                detail = f"連続待機 {self.idle}/25件、直近 {self.last_event}、最終入力から {age/1000:.3f}ms"
                if age>50000:
                    raise ValueError(f"Piの入力が50ms以内に更新されません。{detail}。USB接続とPiの試験表示を確認してください。")
                raise ValueError(f"Piの連続待機が不足しています。{detail}。十字キーを離してプロコンを平置きにしてください。")
            time.sleep(.010)

    def scan(self, initial=False):
        for offset,row in pi._snapshot(self.pipe.stream,self.offset,2*1024*1024):
            pi._need(len(row) in (16,17) and row[0]=="D0" and row[12]=="0"
                     and row[2]==str(self.count+1) and row[7]!="fault")
            if self.session is None:
                self.session = row[1]
            pi._need(row[1]==self.session)
            read,write = map(int,row[3:5])
            pi._need(self.last_read<read<=write and self.last<=read)
            gap = read-self.last_read>50000
            self.last_read = read
            if row[6]!="ok":
                # The Ruby gate independently limits transient USB startup errors.
                pi._need(initial and row[6]=="error" and row[7]=="idle"
                         and row[14] in pi._AGAIN and row[15]=="timeout")
                self.idle = self.press = self.wait_edge = 0
            else:
                raw,out = map(bytes.fromhex,row[10:12])
                pi._need(row[9] in ("-60","-40","-20","0","20","40","60"))
                gz = int(row[9])
                pi._need(len(raw) in (49,64) and len(raw)==len(out)==int(row[5])
                         and raw[0]==out[0]==48 and row[8]=="0"
                         and pi._imu(raw,out,gz))
                self.down = bool(raw[5]&4)
                if gap:
                    self.press = 0
                if len(row)==17:
                    self.wait_edge = 0
                    self.mark(row,raw,out,gz,read,write)
                else:
                    pi._need(not gz and row[7] not in ("start","active","follow_ready"))
                    # Only a neutral -> right edge supplies the Ruby press
                    # token. A delayed zero write cannot authorize a click.
                    if (row[7]!="follow_wait" or gap or self.state=="hold"
                            or not pi._tabletop(raw,out)
                            or row[13:16]!=["1","-","direct"]):
                        self.press = self.wait_edge = 0
                    else:
                        if self.idle:
                            self.wait_edge = read
                        if write-read>10000:
                            self.press = 0
                            if self.wait_edge<=self.used:
                                self.wait_edge = 0
                        elif self.wait_edge and not self.press:
                            # Only an unspent, uninterrupted wait may qualify
                            # again. Require a NEW click after this good write.
                            self.press = self.wait_edge
                            self.fresh_at = write
                if self.index and (not self.press or self.press!=self.used):
                    self.state = "stop"
                neutral = row[7]=="idle" or (not initial and row[7]=="release")
                if (len(row)==16 and neutral
                        and all(not (p[3] or p[4]&63 or p[5]) for p in (raw,out))):
                    self.idle = 1 if gap else self.idle+1
                else:
                    self.idle = 0
            self.last_event = row[7] if re.fullmatch(r"[a-z_]{1,24}",row[7]) else "other"
            self.offset,self.last,self.count = offset,write,self.count+1

    def mark(self,row,raw,out,gz,read,write):
        token = re.fullmatch(r"F([1-9]\d*)\.([1-9]\d*)\.([1-9]\d*)",row[16])
        pi._need(token is not None)
        index,seq,expiry = map(int,token.groups())
        event = row[7]
        # Late reports for an already stopped selection may be in flight.
        pi._need(self.sent.get((index,seq),(None,))[0]==expiry)
        if event in ("release","follow_stop"):
            pi._need(gz==0)
            self.press = 0
            self.state = "stop"
        else:
            pi._need(event in ("start","active") and pi._tabletop(raw,out)
                     and row[13:16]==["1","-","direct"] and write<expiry
                     and write-read<=10000 and gz==self.sent[index,seq][1])
            if self.state!="stop":
                pi._need(index==self.index and self.press==self.used and self.press
                         and self.state==("wait" if event=="start" else "hold"))
                self.state = "hold"

    def hold_hint(self):
        """Observe only. The real press and click are checked in accept()."""
        self.scan()
        now = self.clock()
        if not 0<=now-self.last<=50000:
            return None
        if not self.down:
            return "WAIT"
        if self.wait_edge<=self.used:
            return "RELEASE"
        # Leave time for a new displayed frame after a valid USB report.
        # Neither this margin nor a hint is required by the actual gate.
        if not self.press or now-self.fresh_at<50000 or now<=self.expiry:
            return "WAIT"
        return "READY"

    def accept(self,line):
        pi._need(re.fullmatch(rb"F2 (?:[1-9]\d{0,18} ){4}(?:-60|-40|-20|0|20|40|60)\n",line))
        index,seq,expiry,click,gz = map(int,line.split()[1:])
        self.scan()
        self.pipe._verify(self.pipe._fifo())
        now = self.clock()
        pi._need(0<=now-self.last<=50000,"Piの入力更新が停止しました。")
        reason = None
        if index!=self.index:
            pi._need(index>self.index and seq==1 and gz==0)
            self.index,self.seq,self.click = index,0,click
            # First permit only: allow the 1.5s motion check and bounded
            # click/transport latency. A press after the click never arms.
            if not self.press:
                reason = "WAIT LAG" if self.wait_edge else "HOLD FIRST"
            elif self.press<=self.used:
                reason = "PRESS AGAIN"
            elif self.press>=click:
                reason = "HOLD FIRST"
            elif self.fresh_at>=click:
                reason = "WAIT LAG"
            elif not 0<=now-click<=1_750_000 or now<=self.expiry:
                reason = "TIMING"
            self.state = "stop" if reason else "wait"
            if not reason:
                self.used = self.press
        pi._need(seq==self.seq+1 and expiry>self.expiry and expiry<=now+50000)
        if click!=self.click or expiry<=now or (self.seq and now>=self.expiry):
            self.state = "stop"
        # Never queue movement before the first physically held report.
        if self.state!="hold" and gz:
            self.state = "stop"
        self.seq,self.expiry = seq,expiry
        if self.state!="stop":
            # The worker checks the same physical press again at the USB
            # boundary, including a release/repress after this snapshot.
            command = f"F2 {index} {seq} {expiry} {self.used} {gz}\n".encode("ascii")
            pi._need(os.write(self.pipe.fd,command)==len(command))
            self.sent[index,seq] = (expiry,gz)
            if len(self.sent)>32:
                self.sent.pop(next(iter(self.sent)))
        reply = [index,seq,self.state,time.monotonic_ns()]
        if reason:
            reply.append(reason)
        return reply


def serve(root=None):
    root = Path.home()/"pbm-gyro-logs" if root is None else root
    stream = pipe = relay = None
    def reply(data):
        print(json.dumps(data,separators=(",",":")),flush=True)
    reply({"ready":1})
    try:
        while True:
            # Drain new USB records even during camera setup and target
            # selection. Never write the FIFO or renew permission on a timer.
            if relay is not None and not select.select([sys.stdin.buffer],[],[],.050)[0]:
                relay.scan()
                continue
            # The Mac waits for each response before sending the next line.
            line = sys.stdin.buffer.readline(128)
            received = time.monotonic_ns()
            if not line:
                break
            if line==b"CLOCK\n":
                reply([received,time.monotonic_ns()])
            elif line==b"ATTACH\n" and stream is None:
                stream = pi.open_current(root)
                pipe = FollowPipe(stream,root)
                relay = Relay(pipe)
                reply({"attached":1})
            elif relay is not None and re.fullmatch(rb"HINT [1-9]\d{0,18}\n",line):
                reply(["HINT",int(line.split()[1]),relay.hold_hint()])
            elif relay is not None:
                reply(relay.accept(line))
            else:
                break
    except (OSError,ValueError) as exc:
        reply({"error":str(exc) if isinstance(exc,ValueError) else "PiのD5専用ログまたは通信を確認してください。"})
    finally:
        if pipe is not None:
            pipe.close()
        if stream is not None:
            stream.close()
