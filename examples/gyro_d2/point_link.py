"""D2 point trials. A frame grants at most 50ms. Silence never renews it."""
import inspect
import json
import math
import os
from pathlib import Path
import select
import shlex
import struct
import sys
import time

if __package__ and "." in __package__:
    from ..gyro_d1 import clock_bounds, latency_link, pi_times as pi
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gyro_d1"))
    import clock_bounds
    import latency_link
    import pi_times as pi


def _valid(index, nx, gz, ny, gy, trim):
    return (all(type(n) is int for n in (index, nx, gz, ny, gy, trim)) and
            1 <= index <= 9999 and max(nx, ny) > 0 and
            ((nx == gz == 0) or (nx in (3, 6, 12) and 60 <= abs(gz) <= (160 if nx == 12 else 240))) and
            ((ny == gy == 0) or (ny in (3, 6) and 60 <= abs(gy) <= 160)) and
            trim in (0, -60, 60))


class _Pipe(pi.GatePipe):
    """Pin both siblings to the same directory, even across replacement."""
    def __init__(self, stream, root):
        self.stream = stream
        self.fd = None
        self.directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            identity = os.fstat(stream.fileno())
            self.name, = [name for name in os.listdir(self.directory)
                          if pi.re.fullmatch(r"d0-[a-zA-Z0-9]{8}", name)
                          and os.path.samestat(identity, os.stat(name, dir_fd=self.directory,
                                                                 follow_symlinks=False))]
            self.endpoint = self.name + ".point"
            before = self._fifo()
            self.fd = os.open(self.endpoint, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                              dir_fd=self.directory)
            self._verify(before)
        except BaseException:
            self.close()
            raise


class _Reader:
    """Runs on the Pi. Return counts and event times, never raw input."""
    ABORT_EVENTS = ("point_stop", "manual", "conflict", "imu", "gap", "stale",
                    "fault", "format", "held", "idle", "release", "other")

    def __init__(self, stream):
        self.cursor = c = pi.HeldReader(stream, gate=True, trim=True)
        initial = pi.extract(stream, initial=True, stops=True, gate=True, trim=True, cursor=c)
        pi._need(initial["idle_errors"] == c.startup_errors,
                 "起動時のUSB書込異常の復帰が未確認です。")
        self.index = 0
        self.idle = c.seq
        self.reset()

    def reset(self):
        # Do not rewind the log cursor, input generation, or trial number.
        c = self.cursor
        self.s = dict(id=0, state="idle", startup=c.startup_errors, x=0, y=0, trim=0,
                      first=None, stop=None, last=None, release=None, trim_time=None, seen=c.last_write)
        self.step = 0
        self.plan = None
        self.grants = []
        self.trim = 0

    def ready_mark(self):
        # Also covers an abandoned cue with no press: a real button-up read
        # must postdate every outstanding grant, not just the Mac timeout.
        if (self.s["state"] in ("active", "hold") or
                (self.s["state"] == "aborted" and self.s["abort_event"] != "point_stop") or
                (self.grants and self.cursor.last_read <= self.grants[-1][1])):
            return 0
        return self.idle

    def begin(self, index, mark):
        pi._need(1 <= index <= 9999 and index == self.index+1 and mark > 0)
        if mark != self.ready_mark():
            return 0
        self.index = index
        self.reset()
        return index

    def permit(self, packet, pipe, clock):
        # Everything received from the peer is data, never a file name or code.
        i, expiry, nx, gz, ny, gy, trim = map(int, packet.split()[1:])
        pi._need(packet == f"P1 {i} {expiry} {nx} {gz} {ny} {gy} {trim}\n".encode("ascii"))
        plan = i, nx, gz, ny, gy
        pi._need(_valid(*plan, trim) and i == (self.index or 1)
                 and (not self.plan or self.plan == plan))
        if self.s["state"] in ("release", "aborted"):
            return
        pipe._verify(pipe._fifo())
        now = clock()
        pi._need(0 < expiry - now <= 50000 and 0 <= now - self.cursor.last_read <= 50000,
                 "Pi入力または映像の期限切れです。")
        pi._need(not self.grants or expiry > self.grants[-1][1])
        if trim:
            pi._need(not self.trim and self.s["state"] == "hold" and now-self.s["stop"] >= 150000,
                     "微調整の重複、または待機時間が不足しています。")
            self.trim = trim
        self.index, self.plan = i, plan
        pi._need(os.write(pipe.fd, packet) == len(packet))
        self.grants.append((now, expiry, trim))
        self.grants = self.grants[-16:]

    def scan(self):
        c = self.cursor
        for offset, row in pi._snapshot(c.stream, c.offset, 32768):
            pi._need(len(row) in (16, 17) and row[:3] == ["D0", c.session, str(c.seq+1)] and
                     row[6] == "ok" and row[12] == "0", "Pi試験中に書込異常またはログ欠落があります。")
            read, write = map(int, row[3:5])
            pi._need(c.last_write <= read <= write and 0 < read-c.last_read <= 50000)
            raw, out = map(bytes.fromhex, row[10:12])
            pi._need(len(raw) in (49, 64) and len(raw) == len(out) and raw[0] == out[0] == 48
                     and row[5] == str(len(raw)) and
                     (row[13:16] == ["1", "-", "direct"] or
                      (row[15] == "recovered" and row[14] in pi._AGAIN and 2 <= int(row[13]) <= 6)))
            # The first sequence number of a continuous run of idle reads.
            # A press and release between two polls invalidates the old mark.
            if len(row) == 16 and row[7] == "idle" and not raw[5] & 4:
                self.idle = self.idle or c.seq+1
            else:
                self.idle = 0
            if len(row) == 17:
                self._pressed(row, read, write, raw, out)
            else:
                pi._need(row[8:10] == ["0", "0"] and pi._imu(raw, out, 0))
                s = self.s
                if s["state"] in ("aborted", "release"):
                    # A premature press while picking must not overwrite a
                    # terminal result or hide a later fault in the same log.
                    pi._need((row[7] == "idle" and not raw[5] & 4)
                             or (row[7] in ("held", "point_stop") and raw[5] & 4),
                             "試行間にPiの入力異常を検出しました。")
                else:
                    if row[7] == "release" and not raw[5] & 4 and s["state"] in ("active", "hold"):
                        s.update(state="release", release=write)
                    elif row[7] != "idle" or raw[5] & 4 or s["state"] in ("active", "hold"):
                        # Preserve only the first cause, even if this scan also
                        # sees subsequent held/idle reports. Never echo CSV text.
                        event = row[7] if row[7] in self.ABORT_EVENTS else "other"
                        s.update(state="aborted", abort_event=event, abort_seq=c.seq+1)
            c.offset, c.seq = offset, c.seq + 1
            c.last_read, c.last_write = read, write
            self.s["seen"] = write

    def _pressed(self, row, read, write, raw, out):
        s, event = self.s, row[7]
        pi._need(self.plan and pi._tabletop(raw, out) and write-read <= 10000
                 and row[13:16] == ["1", "-", "direct"])
        i, nx, gz, ny, gy = self.plan
        trim = 0
        pulse = event in ("start", "active")
        if pulse:
            if event == "start":
                pi._need(s["state"] == "idle")
                s.update(id=i, state="active", first=write)
                self.started = read
            pi._need(s["state"] == "active" and self.step < max(nx, ny))
            self.step += 1
            pi._need(all(write < self.started + count*15000
                         for count in (nx, ny) if self.step <= count))
            s.update(last=write, x=min(nx, self.step), y=min(ny, self.step))
        else:
            pi._need(self.step == max(nx, ny) and s["state"] in ("active", "hold"))
            if event == "point_hold":
                s.update(state="hold", stop=s["stop"] or write)
            else:
                pi._need(event in ("point_l", "point_r") and s["state"] == "hold" and
                         not s["trim"] and read - s["stop"] >= 150000)
                trim = -60 if event == "point_r" else 60
                pi._need(self.trim == trim and pi._quiet_trim(raw, trim))
                s.update(trim=trim, trim_time=write)
        pi._need(write < self.started + 1600000)
        pi._need(any(a <= write < b and (not trim or delta == trim) for a, b, delta in self.grants),
                 "有効な映像許可とPiの書込時刻が一致しません。")
        pi._need(row[16] == f"A{i}.{self.step}.{nx}.{gz}.{ny}.{gy}")
        dz = gz if pulse and self.step <= nx else trim
        dy = gy if pulse and self.step <= ny else 0
        pi._need(row[8:10] == [str(dy), str(dz)])
        for j, off in enumerate((13, 25, 37)):
            ax, ay, az, x, y, z = struct.unpack_from("<6h", raw, off)
            sample = (self.step-1)*3+j+1 if dy else ny*3
            angle = math.radians(-gy * .0702 * .005 * sample)
            a, b = math.cos(angle), math.sin(angle)
            ox, oy, oz, u, v, w = struct.unpack_from("<6h", out, off)
            pi._need((oy, u, v, w) == (ay, x, y+dy, z+dz) and
                     abs(ox-(a*ax+b*az)) <= .500001 and abs(oz-(a*az-b*ax)) <= .500001,
                     "PiのIMUと座標指示が一致しません。")


def _serve(root=None):
    def reply(data):
        print(json.dumps(data, separators=(",", ":")), flush=True)

    def now():
        return time.monotonic_ns() // 1000

    stream = pipe = None
    try:
        reply({"ready": 1})
        while True:
            msg = sys.stdin.buffer.readline(80)
            received = time.monotonic_ns()
            if not msg:
                return
            if msg == b"ATTACH\n":
                break
            pi._need(msg == b"CLOCK\n")
            reply([received, time.monotonic_ns()])
        root = Path.home() / "pbm-gyro-logs" if root is None else root
        stream = pi.open_current(root)
        pipe = _Pipe(stream, root)
        reader = _Reader(stream)
        buf = b""
        while True:
            reader.scan()
            pi._need(0 <= now()-reader.cursor.last_read <= 50000, "Piの入力更新が停止しています。")
            # Timestamp the response on the Pi. This is a clock bound only,
            # never a new controller sample or permission to send a command.
            reply(dict(reader.s, idle_mark=reader.ready_mark(), reply_ns=time.monotonic_ns()))
            if not select.select([0], [], [], .020)[0]:
                continue
            part = os.read(0, 1024)
            if not part:
                return
            buf += part
            while b"\n" in buf:
                packet, buf = buf.split(b"\n", 1)
                received = time.monotonic_ns()
                pi._need(len(packet) < 80)
                reader.scan()
                pi._need(0 <= now()-reader.cursor.last_read <= 50000, "Piの入力更新が停止しています。")
                if packet == b"CLOCK":
                    reply({"sync": [received, time.monotonic_ns()]})
                    continue
                if packet.startswith(b"BEGIN "):
                    index, mark = map(int, packet.split()[1:])
                    pi._need(packet == f"BEGIN {index} {mark}".encode("ascii"))
                    began = reader.begin(index, mark)
                    reply(dict(reader.s, began=began, idle_mark=reader.ready_mark(),
                               reply_ns=time.monotonic_ns()))
                    continue
                reader.permit(packet+b"\n", pipe, now)
            pi._need(len(buf) < 80)
    except (OSError, ValueError, TypeError) as exc:
        reply({"error": str(exc) if type(exc) is ValueError else "Piで --aim-point とログを確認してください。"})
    finally:
        if pipe:
            pipe.close()
        if stream:
            stream.close()


def _source():
    # Only the fixed helpers above run remotely. Never include a user string.
    code = Path(pi.__file__).read_text(encoding="utf-8")
    return code + "\nimport math, sys, json, select, time\npi = sys.modules[__name__]\n" + "\n".join(
        inspect.getsource(item) for item in (_valid, _Pipe, _Reader, _serve)) + "\n"


class PointError(RuntimeError):
    pass


def _deadline(probe, received):
    # Pi reply preceded Mac receive. No symmetric-delay assumption. Deduct
    # 250 ppm of elapsed time (D1 assumes <=200 ppm), plus timestamp rounding.
    _, _, pi_send, mac_recv = probe
    elapsed = received + .050 - mac_recv / 1e9
    return int(pi_send / 1000 + elapsed * 999750) - 4


def _lease_probe(initial, previous, pi_ns, mac_ns):
    """Tighten only the one-sided bound. Keep the original session lifetime.

    Each Pi reply necessarily preceded its receipt by the Mac. Discard the
    extra transit slack only if this gives a better bound than the old one.
    A slow or queued reply cannot shorten an existing clock bound.
    """
    sent, pi_received, pi_sent, received = initial
    if (type(pi_ns) is not int or mac_ns < received or pi_ns < pi_sent or
            pi_ns > pi_received + (mac_ns-sent)*1.00025 + 4000):
        raise PointError("Piの応答時刻が初回の時計照合と矛盾しています。")
    _, _, before_pi, before_mac = previous
    if pi_ns-before_pi > (mac_ns-before_mac)*.99975:
        return (None, None, pi_ns, mac_ns)
    return previous


class PointLink:
    def __init__(self, host):
        try:
            argv = latency_link.command(host)
        except (TypeError, ValueError, OSError) as exc:
            raise PointError(str(exc)) from exc
        argv[-1] = "python3 -I -B -u -c " + shlex.quote(_source() + "_serve()")
        self.link = latency_link.Link(argv)
        self.opened = False
        self.probe = self.latest = self.plan = None
        self.lease_probe = None
        self.buf = b""
        self.trim = self.last_frame = 0
        self.index = self.idle_mark = 0
        self.selection = self.pending = self.answer = None

    def __enter__(self):
        try:
            self.link.__enter__()
            self.opened = True
            self.rtt_ms = clock_bounds.preflight(self.link.probes(12))
            return self
        except Exception as exc:
            self.close()
            raise PointError(str(exc)) from exc
        except BaseException:
            self.close()
            raise

    def attach(self):
        try:
            if self.probe is not None or not self.opened:
                raise PointError("接続状態を確認してください。")
            rows = self.link.probes(12)
            self._calibrate(rows)
            p = self.link.process
            p.stdin.write(b"ATTACH\n")
            os.set_blocking(p.stdin.fileno(), False)
            os.set_blocking(p.stdout.fileno(), False)
            # Readiness of the pipe only guarantees a byte, not a full JSON line.
            deadline = time.monotonic() + 4
            while self.latest is None:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([p.stdout], [], [], left)[0]:
                    raise PointError("Piの座標試験に接続できません。")
                self._pump()
            return self.status()
        except Exception as exc:
            self.close()
            raise PointError(str(exc)) from exc

    def _calibrate(self, rows):
        self.rtt_ms = clock_bounds.preflight(rows)
        if self.probe is not None:
            clock_bounds.preflight([self.probe, *rows])
        self.lease_probe = self.probe = min(rows, key=lambda r: r[3]-r[0])
        a,b,c,d = self.probe
        self.offset = (a-b+d-c)/2e9

    def _request(self, packet, expected):
        # Replies share one pipe with the continuous event stream. Never
        # discard controller updates while waiting for a handshake.
        p = self.link.process
        self.pending, self.answer = expected, None
        start = time.monotonic()
        if os.write(p.stdin.fileno(),packet) != len(packet):
            raise PointError("Piへの要求を書き込めません。")
        while self.answer is None:
            left = 1 - (time.monotonic()-start)
            if left <= 0 or not select.select([p.stdout], [], [], left)[0]:
                raise PointError("Piの試行準備がタイムアウトしました。")
            self._pump()
        return self.answer

    def _resync(self):
        rows = []
        for _ in range(8):
            sent = round(time.monotonic()*1e9)
            rows.append((sent, *self._request(b"CLOCK\n", "clock")))
        self._calibrate(rows)

    def ready(self):
        """Poll between trials. No more output until a new explicit BEGIN."""
        try:
            self.selection = 0
            report = self.status()
            if report["state"] == "aborted" and report["abort_event"] != "point_stop":
                raise PointError(f"Piの入力に異常があります（{report['abort_event']}）。")
            if not self.idle_mark:
                return False
            if time.monotonic()-self.probe[3]/1e9 >= 40:
                self._resync()
                self.status()
            self.selection = self.idle_mark
            return bool(self.selection)
        except Exception as exc:
            self.close()
            raise PointError(str(exc)) from exc

    def begin_trial(self):
        """Consume one click. A stale click cannot arm a new physical press."""
        if self.selection is None:
            self.ready()
        mark, self.selection = self.selection, 0
        try:
            index = self.index+1
            if index > 9999:
                raise PointError("試行番号の上限です。")
            if mark:
                self.status()
                self._resync()
                self.status()
                if mark == self.idle_mark:
                    packet = f"BEGIN {index} {mark}\n".encode("ascii")
                    if self._request(packet, index):
                        self.selection = None
                        return index
        except Exception as exc:
            self.close()
            raise PointError(str(exc)) from exc
        raise ValueError("クリック前後に入力が変わりました。十字右を離してもう一度選択してください。")

    def _pump(self):
        if not self.opened or self.probe is None:
            raise PointError("Piとの接続を確認してください。")
        for _ in range(32):
            try:
                part = os.read(self.link.process.stdout.fileno(), 8192)
            except BlockingIOError:
                break
            if not part:
                raise PointError("Piとの通信が停止しました。")
            mac_ns = round(time.monotonic() * 1e9)
            self.buf += part
            while b"\n" in self.buf:
                packet, self.buf = self.buf.split(b"\n", 1)
                msg = json.loads(packet)
                if isinstance(msg, dict) and "error" in msg:
                    raise PointError(str(msg["error"])[:160])
                if isinstance(msg, dict) and set(msg) == {"sync"}:
                    sync = msg["sync"]
                    if self.pending != "clock" or not isinstance(sync,list) or len(sync) != 2:
                        raise PointError("Piの時計応答が不正です。")
                    self.pending, self.answer = None, (*sync, mac_ns)
                    continue
                if isinstance(msg, dict) and "reply_ns" in msg:
                    self.lease_probe = _lease_probe(self.probe, self.lease_probe,
                                                    msg.pop("reply_ns"), mac_ns)
                if isinstance(msg, dict) and "began" in msg:
                    began = msg.pop("began")
                    if (type(self.pending) is not int or type(began) is not int
                            or began not in (0, self.pending)):
                        raise PointError("Piの試行開始応答が不正です。")
                    self.pending, self.answer = None, began
                    if began:
                        if (msg.get("state") != "idle" or msg.get("id") != 0 or
                                msg.get("startup") != self.latest["startup"] or
                                msg.get("seen",0) < self.latest["seen"]):
                            raise PointError("Piの試行開始時に待機状態を確認できません。")
                        self.index, self.trim = began, 0
                        self.plan = self.latest = None
                        self.last_frame = mac_ns / 1e9
                self.idle_mark = msg.pop("idle_mark", 0) if isinstance(msg,dict) else 0
                if type(self.idle_mark) is not int or self.idle_mark < 0:
                    raise PointError("Piの解放確認が不正です。")
                times = ("first", "last", "stop", "release", "trim_time", "seen")
                keys = {"id","state","startup","x","y","trim",*times}
                if isinstance(msg, dict) and msg.get("state") == "aborted":
                    keys.update(("abort_event","abort_seq"))
                    if (msg.get("abort_event") not in _Reader.ABORT_EVENTS
                            or type(msg.get("abort_seq")) is not int or msg["abort_seq"] < 1):
                        raise PointError("Piの中断理由が不正です。")
                if (not isinstance(msg, dict) or set(msg) != keys
                        or msg["state"] not in ("idle","active","hold","release","aborted")
                        or any(type(msg[k]) is not int for k in ("id","startup","x","y","trim","seen"))
                        or not 0 <= msg["startup"] <= 3 or msg["trim"] not in (-60, 0, 60)
                        or any(msg[k] is not None and (type(msg[k]) is not int or
                               not 0 < msg[k] <= msg["seen"]) for k in times)
                        or (msg["id"] and (not self.plan or msg["id"] != self.plan[0]))
                        or (self.latest and msg["seen"] < self.latest["seen"])):
                    raise PointError("Piの座標応答が不正です。")
                if self.latest:
                    old = self.latest
                    if (msg["startup"] != old["startup"] or msg["id"] < old["id"]
                            or msg["x"] < old["x"] or msg["y"] < old["y"]
                            or (old["state"] in ("release", "aborted") and old["state"] != msg["state"])
                            or (old["state"] == "aborted" and any(
                                old[k] != msg[k] for k in ("abort_seq","abort_event")))
                            or any(old[k] is not None and old[k] != msg[k]
                                   for k in ("first", "stop", "release", "trim_time"))):
                        raise PointError("Piの試行状態が逆行しました。")
                if (msg["id"] and (not 0 <= msg["x"] <= self.plan[1]
                                  or not 0 <= msg["y"] <= self.plan[3]
                                  or msg["trim"] not in (0, self.trim))):
                    raise PointError("Piの補正件数または方向が不正です。")
                self.latest = msg
            if len(self.buf) > 2048:
                raise PointError("Piの応答が長すぎます。")

    def status(self):
        try:
            self._pump()
            now = time.monotonic()
            if self.latest is None or now-self.probe[3]/1e9 > 60:
                raise PointError("座標試験の時刻照合が期限切れです。")
            report = self.latest.copy()
            for k in ("first", "last", "stop", "release", "trim_time", "seen"):
                if report[k] is not None:
                    report[k] = report[k]/1e6 + self.offset
            report["age"] = now-report["seen"]
            if not -.020 <= report["age"] <= .100:
                raise PointError("Piのレポートが古いため停止しました。")
            return report
        except Exception as exc:
            self.close()
            raise PointError(str(exc)) from exc

    def send(self, received, index, nx, gz, ny, gy, trim=0):
        """Nonblocking. True is a queued lease or an already finished press.
        Only status() confirms actual writes. No retry of an old frame.
        """
        s = self.status()
        plan = index, nx, gz, ny, gy
        if (self.selection is not None or index != (self.index or 1)
                or not _valid(*plan, trim) or (self.plan and self.plan != plan)
                or type(received) not in (float, int) or not math.isfinite(received)):
            self.close()
            raise PointError("同一押下の指定座標・補正・時刻を確認してください。")
        if s["state"] in ("release", "aborted"):
            return True
        if trim and (self.trim or s["state"] != "hold"):
            self.close()
            raise PointError("微調整のタイミングまたは回数を確認してください。")
        now = time.monotonic()
        if (not self.probe[3]/1e9 <= received <= now <= received+.025
                or received <= self.last_frame):
            return False
        self.last_frame = received
        expiry = _deadline(self.lease_probe, received)
        packet = f"P1 {index} {expiry} {nx} {gz} {ny} {gy} {trim}\n".encode("ascii")
        try:
            if os.write(self.link.process.stdin.fileno(), packet) != len(packet):
                raise PointError("SSHへの書込が不完全です。")
        except (OSError, PointError) as exc:
            self.close()
            raise PointError("SSHの書込が停止しました。") from exc
        self.index, self.plan = index, plan
        self.trim = self.trim or trim
        return True

    def close(self):
        if self.opened:
            self.opened = False
            self.link.__exit__(None, None, None)

    def __exit__(self, *args):
        self.close()
