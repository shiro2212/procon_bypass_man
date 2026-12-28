"""Offline P1 transport. Local subprocesses, synthetic 0x30 reports, no network."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/gyro_d2"))
import point_link as pl

RUBY = r"""
require_relative "examples/gyro_d0/bridge"
require_relative "examples/gyro_d2/point"
io=File.open(ARGV[0],File::RDONLY | File::NONBLOCK)
log=File.open(ARGV[1],"ab")
state={"current_layer_key"=>"up"}
now=0
bridge=GyroD0::Bridge.new(GyroD0::Plan.new(observe: true),
  point: GyroD2::Point.new(io), wait: ->(*) { :timeout },
  shared: -> {state},clock: -> {now},log: log)
STDOUT.sync=true
puts "ok"
STDIN.each_line.with_index do |s,i|
  t,button,permit=s.split.map(&:to_i)
  if permit==1 && !IO.select([io],nil,nil,1)
    abort "no request"
  end
  raw="\x30".b+"\0".b*63
  raw.setbyte(1,i%256)
  raw.setbyte(5,button)
  raw[6,6]="\x00\x08\x80".b*2
  raw[13,36]=[i%30,-150,4095,-11,-7,3].pack("s<*")*3
  now=t
  bridge.receive(raw)
  now=t+800
  bridge.transmit(raw) do |out|
    raise IO::EAGAINWaitWritable if ARGV[2]=="warm" && i==6
    out.bytesize
  end
  bridge.finish
  puts "ok"
end
"""


def logrow(i, event="idle", button=0):
    a = bytearray(64)
    a[0], a[5] = 48, button
    t = 1000000 + i*13000
    return (f"D0,abcdef0123456789,{i},{t},{t+500},64,ok,{event},0,0,"
            f"{a.hex()},{a.hex()},0,1,-,direct\n").encode()


class PointLinkTest(unittest.TestCase):
    def test_wait_before_click_does_not_consume_a_fresh_frames_budget(self):
        # Both clocks have the same rate here. Pi -> Mac transit is 0.7ms.
        initial = (1_000_000_000, 2_000_600_000, 2_000_700_000, 1_001_400_000)
        new = pl._lease_probe(initial, initial, 22_000_000_000, 21_000_700_000)
        # At +20s, a permit based on the first probe alone has lost 5ms.
        self.assertLess(pl._deadline(initial, 21.), 22_045_000)
        self.assertGreater(pl._deadline(new, 21.), 22_049_000)
        self.assertLess(pl._deadline(new, 21.), 22_050_000)
        lag = pl._lease_probe(initial, new, 22_016_000_000, 21_025_000_000)
        self.assertEqual(lag, new)
        for stamp in (True, None, 0, 22_020_000_000):
            with self.assertRaises(pl.PointError):
                pl._lease_probe(initial, new, stamp, 21_001_000_000)
        # A video timestamp is the origin even when the reply is newer.
        for rate in (.9998, 1., 1.0002):
            for delay in (.0001, .009, .025):
                pi = int((2 + 20*rate)*1e9)
                bound = pl._lease_probe(initial, initial, pi, round((21+delay)*1e9))
                self.assertLess(pl._deadline(bound, 21.), (2 + 20.05*rate)*1e6)

    def test_bounds(self):
        self.assertTrue(pl._valid(9999, 12, 160, 0, 0, -60))
        for p in [(True,6,60,0,0,0), (0,3,60,0,0,0), (1,3,200,6,161,0),
                  (1,12,161,3,-60,0), (1,0,0,0,0,0), (1,3,60,0,0,-61)]:
            self.assertFalse(pl._valid(*p))
        with self.assertRaises(pl.PointError):
            pl.PointLink("a@x; echo")
        for elapsed in (.01, 1, 30, 60):
            stamp = pl._deadline((0, 0, 3000000000, 2000000000), 2+elapsed)
            self.assertLess(stamp, 3000000 + (elapsed+.050)*999800)
            self.assertGreater(stamp, 3000000 + elapsed*1000000 + 34000)

    def test_split_initial_reply(self):
        conn=pl.PointLink("test@pi")
        conn.opened=True
        conn.link.process=Mock()
        conn.link.probes=lambda n:[(k,k+10,k+20,k+30) for k in range(1_000_000_000,1_000_001_000,100)]
        data=dict(id=0,state="idle",startup=0,x=0,y=0,trim=0,first=None,stop=None,
                  last=None,release=None,trim_time=None,seen=1_000_000)
        buf=json.dumps(data).encode()+b"\n"
        with patch.object(pl.os,'set_blocking'), patch.object(pl.time,'monotonic',return_value=1.01), \
                patch.object(pl.select,'select',return_value=([1],[],[])) as poll, \
                patch.object(pl.os,'read',side_effect=[buf[:20],BlockingIOError(),buf[20:],
                                                       BlockingIOError(),BlockingIOError()]):
            self.assertEqual(conn.attach()["state"],"idle")
            self.assertEqual(poll.call_count,2)

    def test_bad_serial_and_early_press(self):
        for row in (logrow(2,"point_stop",4), logrow(4),
                    logrow(2).replace(b",ok,",b",error,"), logrow(2).replace(b",0,1,-",b",1,1,-")):
            log = io.BytesIO(logrow(1))
            r = pl._Reader(log)
            log.write(row)
            if b"point_stop" in row:
                log.write(logrow(3, "held", 4))
                r.scan()
                self.assertEqual(r.s["state"], "aborted")
                self.assertEqual((r.s["abort_seq"],r.s["abort_event"]), (2,"point_stop"))
            else:
                with self.assertRaises(ValueError):
                    r.scan()

    def test_click_interlock_and_consumed_ids(self):
        log = io.BytesIO(logrow(1))
        r = pl._Reader(log)
        mark = r.ready_mark()
        log.write(logrow(2,"point_stop",4)+logrow(3,"held",4)+logrow(4))
        r.scan()
        self.assertFalse(r.begin(1,mark))
        self.assertEqual(r.s["state"],"aborted")
        self.assertEqual(r.begin(1,r.ready_mark()),1)
        r.grants.append((1051000,1065000,0))
        self.assertFalse(r.ready_mark())
        log.write(logrow(5))
        r.scan()
        self.assertFalse(r.ready_mark())  # read exactly at previous expiry
        log.write(logrow(6))
        r.scan()
        self.assertEqual(r.begin(2,r.ready_mark()),2)
        self.assertEqual((r.s["id"],r.s["state"],r.grants),(0,"idle",[]))
        with self.assertRaises(ValueError):
            r.begin(2,r.ready_mark())
        with self.assertRaises(ValueError):
            r.permit(b"P1 1 1100000 3 66 0 0 0\n",None,lambda:1079000)
        log.write(logrow(7,"point_stop",4)+logrow(8,"fault",4)+logrow(9))
        with self.assertRaisesRegex(ValueError, "入力異常"):
            r.scan()

    def test_selection_reprobes_without_extending_stale_session(self):
        link = pl.PointLink("test@pi")
        link._pump = Mock()
        link.probe = (0,0,0,10)
        link.latest = dict(id=0,state="idle",startup=0,x=0,y=0,trim=0,first=None,stop=None,
                           last=None,release=None,trim_time=None,seen=41_000_000)
        link.idle_mark, link.offset = 1, 0.
        def fresh():
            link.probe = (41_000_000_000,)*4
        link._resync = Mock(side_effect=fresh)
        with patch.object(pl.time, "monotonic",return_value=41):
            self.assertTrue(link.ready())
        link._resync.assert_called_once()
        with patch.object(pl.time,"monotonic",return_value=102):
            with self.assertRaisesRegex(pl.PointError,"期限切れ"):
                link.begin_trial()
        link._resync.assert_called_once()

    def test_real_clock_while_status_updates_continue(self):
        # Same stdin/stdout protocol as SSH, pinned local pipe, real clocks.
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"d0-00000000"
            log.touch(mode=0o600)
            fifo = log.with_suffix(".point")
            os.mkfifo(fifo,0o600)
            fd = os.open(fifo,os.O_RDONLY|os.O_NONBLOCK)
            stop = threading.Event()
            def idle():
                i = 0
                with log.open("ab",buffering=0) as out:
                    while not stop.is_set():
                        i += 1
                        row = logrow(i).split(b",")
                        row[3] = row[4] = str(time.monotonic_ns()//1000).encode()
                        out.write(b",".join(row))
                        stop.wait(.010)
            thread = threading.Thread(target=idle)
            thread.start()
            try:
                link = pl.PointLink("test@pi")
                link.link.argv = [sys.executable,"-I","-B","-u","-c",
                                  pl._source()+"\n_serve(Path(sys.argv[1]))",tmp]
                with link:
                    link.attach()
                    for i in range(1,5):
                        before = link.probe
                        self.assertTrue(link.ready())
                        self.assertEqual(link.begin_trial(),i)
                        self.assertGreater(link.probe[0],before[3])
                        self.assertEqual(link.status()["id"],0)
                        self.assertFalse(link.send(link.last_frame,i,3,80,0,0))
                    with self.assertRaises(BlockingIOError):
                        os.read(fd, 100)
                    with self.assertRaises(pl.PointError):
                        link.send(time.monotonic(),3,3,80,0,0)
                    self.assertFalse(link.opened)
            finally:
                stop.set()
                thread.join()
                os.close(fd)

    def test_fifo_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"d0-abcdefgh"
            p.write_bytes(logrow(1))
            fifo = p.with_suffix(".point")
            os.mkfifo(fifo, 0o600)
            fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            try:
                with p.open("rb") as log:
                    pipe = pl._Pipe(log, tmp)
                    try:
                        r = pl._Reader(log)
                        for packet in (b"P1 1 1063001 3 66 0 0 0\n", b"P1 1 1013000 3 66 0 0 0\n",
                                       b"P1 1 1063000 3 66 0 0 60\n", b"P1 1 1063000 3 0 0 0 0\n"):
                            with self.assertRaises(ValueError):
                                r.permit(packet, pipe, lambda: 1013000)
                        fifo.unlink()
                        os.mkfifo(fifo, 0o600)
                        with self.assertRaises(ValueError):
                            r.permit(b"P1 1 1063000 3 66 0 0 0\n", pipe, lambda: 1013000)
                    finally:
                        pipe.close()
            finally:
                os.close(fd)

    @unittest.skipUnless(shutil.which("ruby"), "Ruby interop")
    def test_worker_and_ruby(self):
        for warm, plan, mode in [(False, (6,-160,3,-157), "point"),
                                 (False, (6,-171,6,-121), "multi"),
                                 (True, (6,-160,3,-130), "trim"),
                                 (False, (3,155,6,160), "early"),
                                 (False, (12,160,0,0), "expiry"),
                                 (False, (0,0,6,150), "hold")]:
            with self.subTest(plan=plan, mode=mode), tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp)/"d0-01234567"
                log.touch(mode=0o600)
                fifo = log.with_suffix(".point")
                os.mkfifo(fifo, 0o600)
                with subprocess.Popen(["ruby","-e",RUBY,str(fifo),str(log),"warm" if warm else "clean"],
                                      text=True, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                    self.assertEqual(proc.stdout.readline(), "ok\n")
                    self.run_local(proc, log, plan, mode, warm)

    def run_local(self, proc, log, plan, mode, warm):
        # Simulated monotonic time progresses only on a synthetic HID read.
        # No wall-clock sleep is relied on for 50ms expiry tests.
        t = 8000000

        def emit(button, permit=False, delta=13000):
            nonlocal t
            t += delta
            proc.stdin.write(f"{t} {button} {int(permit)}\n")
            proc.stdin.flush()
            self.assertEqual(proc.stdout.readline(), "ok\n")

        for _ in range(160 if warm else 2):
            emit(0)
        agent = pl._source() + """
from types import SimpleNamespace
log=Path(sys.argv[1])
def clock():
    return int(log.read_bytes().splitlines()[-1].split(b',')[4])*1000
time=SimpleNamespace(monotonic_ns=clock)
_serve(log.parent)
"""
        link = pl.PointLink("test@pi")
        link.link.argv = [sys.executable,"-I","-B","-u","-c",agent,str(log)]
        def probes(_):
            return [(n-10000,n,n,n+10000) for n in range(t*1000-200000,t*1000,40000)]
        link.link.probes = probes
        clock = SimpleNamespace(monotonic=lambda: (t+1000)/1e6)

        def wait():
            end = time.monotonic()+1
            while time.monotonic() < end:
                s = link.status()
                if s["seen"] >= (t+790)/1e6:
                    return s
                time.sleep(.001)
            self.fail("no Pi status")

        with patch.object(pl, "time", clock), link:
            self.assertEqual(link.attach()["startup"], int(warm))
            if mode == "multi":
                # Synthetic time is frozen between HID reports. The separate
                # real-clock test exercises CLOCK on the same control channel.
                link._resync = lambda: link._calibrate(probes(12))
                for i,(trial,finish) in enumerate([
                        (plan,"hold"), ((0,0,6,134),"early"), ((12,160,0,0),"expiry"),
                        ((3,-123,3,68),"no_press"), ((3,111,6,-122),"hold")],1):
                    emit(0)
                    wait()
                    self.assertTrue(link.ready())
                    self.assertEqual(link.begin_trial(),i)
                    self.assertEqual(link.status()["state"],"idle")
                    emit(0)
                    wait()
                    for step in range(12):
                        authorize = finish != "expiry" or step < 4
                        if authorize:
                            self.assertTrue(link.send(clock.monotonic()-.0004,i,*trial))
                        emit(4 if step and finish != "no_press" else 0,authorize)
                        s = wait()
                        if step == 0 or finish == "no_press":
                            self.assertEqual(s["id"],0)
                        else:
                            self.assertEqual(s["id"],i)
                        if finish == "early" and step == 1:
                            break
                    if finish == "expiry":
                        self.assertEqual((s["state"],s["abort_event"]),("aborted","point_stop"))
                        self.assertFalse(link.ready())
                        with self.assertRaises(ValueError):
                            link.begin_trial()
                        emit(4)
                        wait()
                        self.assertFalse(link.ready())
                    elif finish == "hold":
                        self.assertEqual((s["state"],s["x"],s["y"]),("hold",trial[0],trial[2]))
                    else:
                        self.assertEqual(s["state"],"idle" if finish=="no_press" else "active")
                    emit(0)
                    s = wait()
                    if finish in ("early","hold"):
                        self.assertEqual((s["state"],s["id"]),("release",i))
                    if finish != "expiry":
                        self.assertFalse(link.ready())
                    for _ in range(4):
                        emit(0)
                    wait()
                    self.assertTrue(link.ready())
                    if i == 1:
                        # A complete extra press between selection and BEGIN
                        # invalidates that click, even though D-right is up.
                        emit(4)
                        emit(0)
                        wait()
                        with self.assertRaisesRegex(ValueError,"クリック"):
                            link.begin_trial()
                        self.assertTrue(link.opened)
                        self.assertEqual(link.index,i)
                return
            if mode == "point":
                # Complete single shot with 60 Hz frames, independent controller
                # cadence, lagged XY motion and one actual FIFO trim. No device.
                from point_control import Shot, Sample
                shot = Shot((30,-19))
                self.assertEqual(shot.command,plan)
                for frame in range(135):
                    s = wait()
                    received = clock.monotonic()-.0004
                    travel = min(1.,max(0.,(frame-49)/5))
                    sample = Sample(received-.009,received,24*travel,-19*travel,.95)
                    label, grant = shot.update(sample,s,clock.monotonic())
                    if shot.done:
                        self.assertEqual((s["x"],s["y"],s["trim"]), (6,3,-60))
                        self.assertEqual(shot.score(s)["error"],6)
                        self.assertFalse(shot.score(s)["hit"])
                        break
                    if grant is not None:
                        self.assertTrue(link.send(received,1,*plan,grant))
                    down = 42 <= frame < 115
                    # One pair of short reports in every five video frames.
                    if frame % 5 == 3:
                        emit(4 if down else 0,grant is not None,8333)
                        emit(4 if down else 0,False,8334)
                    else:
                        emit(4 if down else 0,grant is not None,16667)
                self.assertTrue(shot.done)
                return
            if mode == "early":
                emit(4)
                self.assertEqual(wait()["state"], "aborted")
                return
            self.assertFalse(link.send(clock.monotonic()-.080,1,*plan))
            for step in range(26):
                grant = -60 if mode == "trim" and step == 22 else 0
                authorized = mode != "expiry" or step < 4
                if authorized:
                    self.assertTrue(link.send(clock.monotonic()-.0004, 1, *plan, grant))
                emit(4 if step else 0, authorized)
                s = wait()
                if s["state"] == "aborted":
                    self.assertEqual(mode, "expiry")
                    self.assertEqual(s["abort_event"], "point_stop")
                    self.assertGreater(s["abort_seq"], 2)
                    self.assertLessEqual(s["x"], 6)
                    return
            self.assertEqual((s["state"],s["x"],s["y"]), ("hold",plan[0],plan[2]))
            self.assertLess(s["first"],s["last"])
            self.assertLess(s["last"],s["stop"])
            self.assertEqual(s["trim"], -60 if mode == "trim" else 0)
            emit(0)
            self.assertEqual(wait()["state"], "release")
            self.assertTrue(link.send(clock.monotonic()-.0004, 1, *plan))
            emit(0)
            self.assertEqual(wait()["state"], "release")


if __name__ == "__main__":
    unittest.main()
