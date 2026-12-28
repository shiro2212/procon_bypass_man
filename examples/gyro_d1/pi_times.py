"""Read D0 timestamps. GATES, TRIMS and DUOS use separate, pinned test FIFOs."""
import os
from pathlib import Path
import re
import stat
import struct


_ORDER = (1, 2, 9, 10, 11, 12)*2
DUO_DIR = "RLLRRL"*2
DUO_TWO = (2,4,5,7,9,12)
_BAD = "Piログに欠落・形式異常・時刻の不整合があります。"
_PRESS = "Piの押下順・解放・補正件数が水平6回×2周と一致しません。"
_PACKET = re.compile("30[0-9a-f]+")
_CAUSE = re.compile("[-A-Za-z0-9_:]{1,100}")
_AGAIN = ("IO::EAGAINWaitWritable", "Errno::EAGAIN", "Errno::EWOULDBLOCK")
_STARTUP = "Piの起動時の書込失敗または復帰記録が条件外です。"


def _need(ok, message=_BAD):
    if not ok:
        raise ValueError(message)


def open_current(root=None, *, gate=False, trim=False, duo=False):
    """Select once, never follow a new path midway through a measurement."""
    _need(type(trim) is bool and (not trim or gate is True))
    _need(type(duo) is bool and (not duo or trim))
    root = Path.home() / "pbm-gyro-logs" if root is None else Path(root)
    try:
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            candidates = []
            for name in os.listdir(directory):
                if re.fullmatch(r"d0-[a-zA-Z0-9]{8}", name):
                    s = os.stat(name, dir_fd=directory, follow_symlinks=False)
                    if stat.S_ISREG(s.st_mode):
                        candidates.append((s.st_mtime_ns, name, s))
            candidates.sort(reverse=True)
            _need(candidates and (len(candidates)==1 or candidates[0][0]!=candidates[1][0]),
                  "最新のPiログを特定できません。Piの水平試験を確認してください。")
            _, name, chosen = candidates[0]
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                actual = os.fstat(fd)
                _need(stat.S_ISREG(actual.st_mode) and os.path.samestat(chosen, actual))
                stream = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            if not gate:
                return stream
            try:
                return stream, GatePipe(directory, name, stream,trim=trim,duo=duo)
            except BaseException:
                stream.close()
                raise
        finally:
            os.close(directory)
    except OSError:
        raise ValueError("Piの水平試験ログを開けません。") from None


class GatePipe:
    """A pinned FIFO. Each explicit handshake has its own endpoint.

    The directory, log and FIFO must still designate the same sibling pair
    when a one-shot request arrives. The downstream process rechecks both
    release and expiry on an actual controller report.
    """
    def __init__(self, directory, name, stream, *, trim=False, duo=False):
        _need(type(trim) is bool and type(duo) is bool and (not duo or trim))
        self.trim, self.duo = trim, duo
        self.second_ticket = None
        self.queued_second = {}
        self.endpoint = name + (".duo" if duo else ".trim" if trim else ".gate")
        self.name, self.stream = name, stream
        self.directory = os.dup(directory)
        self.fd = None
        self.attempted = set()
        self.queued = {}
        self.ticket = None
        try:
            chosen = self._fifo()
            self.fd = os.open(self.endpoint, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                              dir_fd=self.directory)
            self._verify(chosen)
        except (OSError, ValueError):
            self.close()
            raise ValueError("Piの試験用パイプを確認できません。専用の測定モードを起動してください。") from None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.directory is not None:
            os.close(self.directory)
            self.directory = None

    def _fifo(self):
        entry = os.stat(self.endpoint, dir_fd=self.directory, follow_symlinks=False)
        _need(stat.S_ISFIFO(entry.st_mode) and stat.S_IMODE(entry.st_mode)==0o600
              and entry.st_uid==os.geteuid() and entry.st_nlink==1)
        return entry

    def _verify(self, chosen):
        f = os.fstat(self.fd)
        _need(stat.S_ISFIFO(f.st_mode) and stat.S_IMODE(f.st_mode)==0o600
              and f.st_uid==os.geteuid() and f.st_nlink==1 and os.path.samestat(chosen, f))
        log = os.stat(self.name, dir_fd=self.directory, follow_symlinks=False)
        _need(stat.S_ISREG(log.st_mode) and log.st_uid==os.geteuid() and
              os.path.samestat(os.fstat(self.stream.fileno()), log))

    def observe(self, result):
        self.second_ticket = None
        self.ticket = result.copy() if result["held"] else None

    def forward(self, cursor, index, direction, expiry_us, read_us, clock):
        return self._dispatch(cursor,index,direction,expiry_us,read_us,clock,second=False)

    def second(self, cursor, index, direction, expiry_us, read_us, clock):
        return self._dispatch(cursor,index,direction,expiry_us,read_us,clock,second=True)

    def _dispatch(self, cursor, index, direction, expiry_us, read_us, clock, *, second):
        # Consume either grant even on a malformed request. No retry or
        # independent extension of a second report's validity is possible.
        previous = self.second_ticket if second else self.ticket
        self.second_ticket = self.ticket = None
        queued = False
        used = self.queued_second if second else self.attempted
        reason = "duplicate" if type(index) is int and index in used else "no_ticket"
        if (cursor.gate and cursor.trim == self.trim and cursor.duo == self.duo and
                cursor.stream is self.stream and previous and type(index) is int and
                previous["index"]==index and index not in used and type(expiry_us) is int and
                direction in ("R","L") and (not self.duo or (1 <= index <= len(DUO_DIR)
                and direction == DUO_DIR[index-1])) and (not second or
                (self.duo and index in DUO_TWO and self.queued[index][2]==expiry_us
                 and previous["first_reply_us"]<=read_us))):
            if not second:
                self.attempted.add(index)
            reason = "expired"
            if (previous["stop_us"]+100000 <= previous["reply_us"] <= read_us
                    < expiry_us <= previous["reply_us"]+50000):
                check = cursor.check(index, read_us, clock)
                if (check["held"] and check["stop_us"]==previous["stop_us"]
                        and self._can_deliver(cursor.events[-1],index,second)):
                    start = cursor.events[-1]["read_us"]
                    if self.trim:
                        # Earlier commands must already be identifiable, including
                        # their first uncorrected report, before a new dispatch.
                        self.verify_markers(cursor.events[:-1])
                    verb = "F2" if second else "F1" if self.duo else "T1" if self.trim else "G1"
                    message = f"{verb} {start} {expiry_us} {direction}\n".encode("ascii")
                    try:
                        reason = "pipe_invalid"
                        self._verify(self._fifo())
                        if self.stream.seek(0, os.SEEK_END)!=cursor.offset:
                            reason = "pending_log"
                        elif check["reply_us"] <= clock() < min(expiry_us, start+700000):
                            reason = "pipe_write"
                            queued = os.write(self.fd, message)==len(message)
                            if queued:
                                ledger = self.queued_second if second else self.queued
                                ledger[index] = direction, read_us, expiry_us
                        else:
                            reason = "expired"
                    except (OSError, ValueError):
                        # Missing reader, backpressure, or a replaced path. No retry.
                        queued = False
                elif cursor.invalid:
                    reason = "invalid_log"
                elif cursor.pending:
                    reason = "pending_log"
                elif not second and len(cursor.events)==index and "gate_dir" in cursor.events[-1]:
                    reason = "duplicate"
                else:
                    reason = "not_held"
        result = dict(index=index,queued=queued,read_us=read_us,reply_us=clock())
        if self.trim:
            result["reason"] = "queued" if queued else reason
        if self.duo and queued and not second and index in DUO_TWO:
            self.second_ticket = dict(previous, first_reply_us=result["reply_us"])
        return result

    def _can_deliver(self, event, index, second):
        # F1 may be pending or already committed. An intervening neutral
        # report closes the pair. The Ruby receiver checks the raw device
        # sequence too, so a pending log append cannot reopen an old slot.
        if "gate_dir" not in event:
            return True
        if not second or "trim_stop_us" in event or "second_write_us" in event:
            return False
        direction, sent, expiry = self.queued[index]
        return (event["gate_dir"]==direction and sent <= event["gate_write_us"] < expiry)

    def verify_markers(self, events):
        for index, event in enumerate(events, 1):
            if "second_write_us" in event or "second_read_us" in event:
                _need(self.duo and index in DUO_TWO and index in self.queued_second and
                      index in self.queued and "gate_dir" in event and "trim_stop_us" in event and
                      "second_write_us" in event and "second_read_us" in event, _PRESS)
                direction, sent, expiry = self.queued_second[index]
                _need(direction==event["gate_dir"] and expiry==self.queued[index][2] and
                      sent <= event["second_write_us"] < expiry and
                      event["gate_write_us"] < event["second_read_us"] <= event["second_write_us"]
                      < event["trim_stop_us"], _PRESS)
            if "gate_dir" in event:
                _need(index in self.queued, _PRESS)
                direction, read_us, expiry_us = self.queued[index]
                _need(event["gate_dir"]==direction and
                      read_us <= event["gate_write_us"] < expiry_us, _PRESS)
                _need(("trim_stop_us" in event)==self.trim, _PRESS)
                if self.trim:
                    _need(event["gate_write_us"] < event["trim_stop_us"] <= event["release_us"], _PRESS)


def _snapshot(stream, offset=0, budget=512*1024):
    end = stream.seek(0, os.SEEK_END)
    _need(0 < end <= 64*1024*1024, "Piログが空または大きすぎます。")
    remaining = end-offset
    _need(not offset or 0 <= remaining <= budget)
    stream.seek(offset)
    while remaining:
        line = stream.readline(min(remaining, 513))
        _need(0 < len(line) <= 512)
        remaining -= len(line)
        _need(line.isascii())
        if isinstance(line, bytes):
            line = line.decode("ascii")
        if not line.endswith("\n"):
            _need(not remaining and (line.startswith("D0,") or "D0,".startswith(line)))
            return  # One unfinished append can be retried on the next snapshot.
        yield end-remaining, line[:-1].split(",")


def _imu(raw, output, gz):
    if not gz:
        return raw[13:49] == output[13:49]
    for i in (13, 25, 37):
        if raw[i:i+10] != output[i:i+10]:
            return False
        z = struct.unpack_from("<h", raw, i+10)[0]
        if struct.unpack_from("<h", output, i+10)[0] != max(-32768, min(32767, z+gz)):
            return False
    return True


def _tabletop(raw, output):
    # Mirror Pulse.alone?, tilted? and Pitch.tabletop?. The PBM held
    # latch alone does not re-evaluate those after the pulse has ended.
    if (raw[3] or raw[4] & 0x3f or raw[5] != 4 or
            output[3] or output[4] & 0x3f or output[5] or raw[6:12] != output[6:12]):
        return False
    for i in (6, 9):
        x = raw[i] | ((raw[i+1] & 15) << 8)
        y = (raw[i+1] >> 4) | (raw[i+2] << 4)
        if (x-2048)**2 + (y-2048)**2 > 400**2:
            return False
    for i in (13, 25, 37):
        x,y,z,gx,gy,gz = struct.unpack_from("<6h",raw,i)
        if (not 3072**2 <= x*x+y*y+z*z <= 5120**2 or abs(z)<2800 or
                max(abs(gx),abs(gy),abs(gz)) >= 120):
            return False
    return True


def _quiet_trim(raw, delta):
    # Match the receiver's additional manual-priority guard at the exact
    # corrected report, for all three little-endian gyro samples.
    for offset in (19,31,43):
        x,y,z = struct.unpack_from("<3h",raw,offset)
        if max(abs(x),abs(y),abs(z)) >= 40 or (z*delta < 0 and abs(z) >= 12):
            return False
    return True


class HeldReader:
    """Read only new complete records from the descriptor pinned at TAPS.

    END independently replays the entire session. Never cache a positive
    answer across a release, short read, stale sample or parsing failure.
    """
    def __init__(self, stream, *, gate=False, trim=False, duo=False):
        _need(type(trim) is bool and (not trim or gate is True))
        _need(type(duo) is bool and (not duo or trim))
        self.duo = duo
        self.trim = trim
        self.stream = stream
        self.gate = gate
        self.events = []
        self.session = None
        self.seq = self.offset = self.last_read = self.last_write = self.idle_errors = 0
        self.initial_sequence = None
        self.startup_errors = 0
        self.idle_seen = self.eligible = self.invalid = False
        self.pending = False
        self.phase = "idle"

    def check(self, index, read_us, clock):
        _need(type(index) is int and 1 <= index <= len(_ORDER))
        stop = 0
        if not self.invalid and self.offset:
            try:
                # The first pass may span a controller report. Catch up at
                # most twice, including any intervening release. A partial
                # row or continued appends leave the answer negative.
                for budget in (512*1024,4096,4096):
                    _scan(self, initial=False, stops=True, budget=budget)
                    self.pending = self.stream.seek(0,os.SEEK_END) != self.offset
                    if self.pending:
                        continue
                    if (self.idle_errors == self.startup_errors and self.eligible and self.phase == "held"
                            and len(self.events) == index):
                        e = self.events[-1]
                        if e["count"] == (12 if e["trial"]>10 else 6):
                            stop = e["stop_us"]
                    break
            except (ValueError, OSError):
                self.invalid = True
        reply_us = clock()
        held = (0 < stop <= self.last_read <= self.last_write <= reply_us
                and 0 < read_us <= reply_us and reply_us-self.last_read <= 40000)
        return dict(index=index, held=held, seen_us=self.last_read, stop_us=stop if held else 0,
                    read_us=read_us, reply_us=reply_us)


def extract(stream, *, initial=False, stops=False, cursor=None, gate=False, gate_cutoff=None, trim=False, duo=False):
    """Export successful USB timestamps only. No raw input leaves the Pi.

    A stop can precede physical release. In stops mode, record both USB
    completions and keep short presses that end cleanly on physical up.
    release_read_us and release_us are the read and write completion
    times of the same first report with the physical button up.
    The top-level last_us always denotes the latest controller read.
    """
    _need(not gate or stops)
    _need(type(trim) is bool and (not trim or gate is True))
    _need(type(duo) is bool and (not duo or trim))
    if gate_cutoff is not None:
        _need(gate and not initial and type(gate_cutoff) is int and gate_cutoff > 0, _STARTUP)
    if cursor is not None:
        _need(initial and stops and stream is cursor.stream and not cursor.offset and
              cursor.gate==gate and cursor.trim==trim and cursor.duo==duo)
    state = cursor if cursor is not None else HeldReader(stream,gate=gate,trim=trim,duo=duo)
    state.initial_sequence = gate_cutoff
    _scan(state, initial=initial, stops=stops)
    _need(state.idle_seen and state.last_read and state.phase == "idle" and
          len(state.events) == (0 if initial else len(_ORDER)), _PRESS)
    if gate_cutoff is not None:
        _need(state.seq >= gate_cutoff, _STARTUP)
    if initial and gate:
        state.initial_sequence = state.seq
    result = dict(events=state.events.copy(), idle_errors=state.idle_errors, last_us=state.last_read)
    if gate and state.startup_errors:
        result["startup_errors"] = state.startup_errors
    return result


def _scan(state, *, initial, stops, budget=512*1024):
    events = state.events
    session, phase, idle_seen = state.session, state.phase, state.idle_seen
    last_read, last_write, idle_errors = state.last_read, state.last_write, state.idle_errors
    # A recovery marker is valid only in the initial snapshot. Both that
    # snapshot and END parse from line 1; incremental scans cannot recover.
    first_read = 0
    recovery_ok = state.seq == 0
    streak = since = 0
    if events:
        e = events[-1]
        limit = 12 if e["trial"] > 10 else 6
    for seq, (offset,fields) in enumerate(_snapshot(state.stream,state.offset,budget), state.seq+1):
        _need(len(fields) in (16, 17) and fields[0] == "D0")
        _, sid, number, read, write, size, status, event, dy, dz, a, b, lost, tries, cause, result = fields[:16]
        if session is None:
            _need(re.fullmatch("[0-9a-f]{16}", sid))
            session = sid
        _need(number == str(seq) and session == sid and lost == "0")
        _need(read.isdigit() and write.isdigit() and len(read)<=19 and len(write)<=19)
        read, write = int(read), int(write)
        _need(last_read < read <= write and last_write <= read)
        _need(len(a) == len(b) and len(a) in (98,128)
              and _PACKET.fullmatch(a) and _PACKET.fullmatch(b))
        raw, output = bytes.fromhex(a), bytes.fromhex(b)
        down = bool(raw[5] & 4)
        if initial and down:
            raise ValueError("Piで既に押下があります。Piの水平試験を起動し直してください。")
        _need(_CAUSE.fullmatch(cause))
        if status == "ok":
            _need(size == str(len(raw)) and
                  ((result == "direct" and tries == "1" and cause == "-") or
                   (result == "recovered" and tries in ("2","3","4","5","6") and cause != "-")))
        else:
            _need(not events and not down and status == "error" and event == "idle" and
                  size == "-1" and result in ("timeout","limit","superseded") and
                  tries in ("1","2","3","4","5","6") and cause != "-",
                  "Piの試験中に書込失敗または未送信があります。")
            idle_errors += 1

        _need(dy == "0")
        if state.gate and not events:
            if seq == 1:
                first_read = read
            if status != "ok" or event == "gate_ready":
                _need(not state.startup_errors and
                      (state.initial_sequence is None or seq <= state.initial_sequence), _STARTUP)
            # A successful cold-start IMU/gap indication before the first
            # timeout is permitted. After it, only an idle streak can recover.
            if down or output[5] & 4 or (idle_errors and event not in ("idle", "gate_ready")):
                recovery_ok = False
            if status != "ok":
                recovery_ok = (recovery_ok and result=="timeout" and cause in _AGAIN
                               and read-first_read <= 1000000 and idle_errors <= 3)
                streak = 0
            elif idle_errors and recovery_ok:
                if not streak or read-last_read > 50000:
                    streak, since = 0, read
                streak += 1
            if event == "gate_ready":
                _need(recovery_ok and 1 <= idle_errors <= 3 and streak >= 50
                      and read-since >= 1000000, _STARTUP)
                state.startup_errors = idle_errors
                event = "idle"
        if status == "ok" and event == "idle":
            idle_seen = True
        if down or phase != "idle":
            _need(last_read and read-last_read <= 50000, _PRESS)
        if event in ("start","active"):
            _need(down and not output[5] & 4, _PRESS)
            if event == "start":
                _need(idle_seen and phase == "idle" and len(events) < len(_ORDER), _PRESS)
                events.append(dict(trial=_ORDER[len(events)], read_us=read, write_us=write, count=0))
                state.eligible = True
            else:
                _need(phase == "pulse", _PRESS)
            e = events[-1]
            trial = e["trial"]
            limit = 12 if trial > 10 else 6
            e["count"] += 1
            if stops:
                e["last_us"] = write
            _need(e["count"] <= limit and read-e["read_us"] < limit*15000, _PRESS)
            _need(fields[16:] == ["C%02d.%d" % (trial, e["count"])], _PRESS)
            gz = (240 if trial in (9,10) else 160) * (-1 if trial % 2 else 1)
            _need(dz == str(gz), _PRESS)
            phase = "pulse"
        else:
            second = state.duo and event in ("duo_r","duo_l")
            marker = second or (state.gate and event in (("trim_r","trim_l") if state.trim else ("gate_r","gate_l")))
            gz = 0
            if marker and state.trim:
                gz = -60 if event.endswith("_r") else 60
                _need(phase == "held" and result=="direct" and _quiet_trim(raw,gz), _PRESS)
            _need(len(fields) == 16 and dz == str(gz), _PRESS)
            if phase == "pulse":
                if down:
                    _need(event == "timeout" and (stops or e["count"] >= 3), _PRESS)
                    # A shortened timeout must still reach the duration cap.
                    _need(e["count"] == limit or write-e["read_us"] >= limit*15000, _PRESS)
                else:
                    _need(event == "release" and (stops or e["count"] == limit), _PRESS)
                if stops:
                    e.update(stop_us=write, end=event)
                    if not down:
                        e.update(release_read_us=read, release_us=write)
                phase = "held" if down else "idle"
            elif phase == "held":
                if marker:
                    _need(stops and down and state.eligible and _tabletop(raw,output) and
                          e["count"]==limit and
                          idle_errors == state.startup_errors and
                          e["stop_us"]+100000 <= read <= write <= e["read_us"]+700000
                          and write-read <= 10000, _PRESS)
                    direction = event[-1].upper()
                    _need(not state.duo or direction==DUO_DIR[len(events)-1], _PRESS)
                    if second:
                        _need(len(events) in DUO_TWO and e.get("gate_dir")==direction
                              and "trim_stop_us" not in e and "second_write_us" not in e
                              and e["gate_write_us"]==last_write < read, _PRESS)
                        e.update(second_read_us=read,second_write_us=write)
                    else:
                        _need("gate_dir" not in e, _PRESS)
                        e.update(gate_dir=direction,gate_read_us=read,gate_write_us=write)
                else:
                    _need(event == ("held" if down else "idle"), _PRESS)
                    if state.trim and "gate_dir" in e and "trim_stop_us" not in e:
                        # Only the very next successful report can end a trim.
                        # Nonzero deltas, tags and IMU mismatch invalidate it.
                        _need(write > e.get("second_write_us",e["gate_write_us"]), _PRESS)
                        e["trim_stop_us"] = write
                if not down:
                    if stops:
                        e.update(release_read_us=read, release_us=write)
                    phase = "idle"
            else:
                _need(not down and event in ("idle","gap","stale","imu"), _PRESS)
        _need(_imu(raw, output, gz), "PiログでIMUの補正量が一致しません。")
        if down and state.eligible:
            state.eligible = _tabletop(raw, output)
        last_read, last_write = read, write
        state.seq, state.offset = seq, offset
        state.last_read, state.last_write = read, write
    state.session, state.phase = session, phase
    state.idle_seen, state.idle_errors = idle_seen, idle_errors
