"""Read-only, stdlib-only timestamp extraction for an active D0 horizontal log."""
import os
from pathlib import Path
import re
import stat
import struct


_ORDER = (1, 2, 9, 10, 11, 12)*2
_BAD = "Piログに欠落・形式異常・時刻の不整合があります。"
_PRESS = "Piの押下順・解放・補正件数が水平6回×2周と一致しません。"


def _need(ok, message=_BAD):
    if not ok:
        raise ValueError(message)


def open_current(root=None):
    """Select once, never follow a new path midway through a measurement."""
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
                return os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
        finally:
            os.close(directory)
    except OSError:
        raise ValueError("Piの水平試験ログを開けません。") from None


def _snapshot(stream):
    remaining = stream.seek(0, os.SEEK_END)
    _need(0 < remaining <= 64*1024*1024, "Piログが空または大きすぎます。")
    stream.seek(0)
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
        yield line[:-1].split(",")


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


def extract(stream, *, initial=False, stops=False):
    """Export successful USB timestamps only. No raw input leaves the Pi.

    A stop can precede physical release. In stops mode, record both USB
    completions and keep short presses that end cleanly on physical up.
    release_read_us and release_us are the read and write completion
    times of the same first report with the physical button up.
    The top-level last_us always denotes the latest controller read.
    """
    events = []
    session = None
    idle_errors = last_read = last_write = 0
    idle_seen = False
    phase = "idle"
    for seq, fields in enumerate(_snapshot(stream), 1):
        _need(len(fields) in (16, 17) and fields[0] == "D0")
        _, sid, number, read, write, size, status, event, dy, dz, a, b, lost, tries, cause, result = fields[:16]
        if session is None:
            _need(re.fullmatch("[0-9a-f]{16}", sid))
            session = sid
        _need(number == str(seq) and session == sid and lost == "0")
        _need(all(v.isdigit() and len(v)<=19 for v in (read,write)))
        read, write = int(read), int(write)
        _need(last_read < read <= write and last_write <= read)
        _need(len(a) == len(b) and len(a) in (98,128)
              and all(re.fullmatch("30[0-9a-f]+", v) for v in (a,b)))
        raw, output = bytes.fromhex(a), bytes.fromhex(b)
        down = bool(raw[5] & 4)
        if initial and down:
            raise ValueError("Piで既に押下があります。Piの水平試験を起動し直してください。")
        _need(re.fullmatch("[-A-Za-z0-9_:]{1,100}", cause))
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
        if status == "ok" and event == "idle":
            idle_seen = True
        if down or phase != "idle":
            _need(last_read and read-last_read <= 50000, _PRESS)
        if event in ("start","active"):
            _need(down and not output[5] & 4, _PRESS)
            if event == "start":
                _need(idle_seen and phase == "idle" and len(events) < len(_ORDER), _PRESS)
                events.append(dict(trial=_ORDER[len(events)], read_us=read, write_us=write, count=0))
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
            _need(len(fields) == 16 and dz == "0", _PRESS)
            gz = 0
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
                _need(event == ("held" if down else "idle"), _PRESS)
                if not down:
                    if stops:
                        e.update(release_read_us=read, release_us=write)
                    phase = "idle"
            else:
                _need(not down and event in ("idle","gap","stale","imu"), _PRESS)
        _need(_imu(raw, output, gz), "PiログでIMUの補正量が一致しません。")
        last_read, last_write = read, write
    _need(idle_seen and last_read and phase == "idle" and len(events) == (0 if initial else len(_ORDER)), _PRESS)
    return dict(events=events, idle_errors=idle_errors, last_us=last_read)
