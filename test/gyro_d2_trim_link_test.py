"""Synthetic trim traffic in private FIFOs. No SSH, USB or game devices."""
from contextlib import contextmanager
import io
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock

from gyro_d2_forward_test import append, local, paired, records, startup
from gyro_d1_pi_times_test import serialize
from latency_link import Link
from pi_times import extract


def mark(row, direction="R", base=3):
    delta=-60 if direction=="R" else 60
    row[7]="trim_"+direction.lower()
    row[9]=str(delta)
    for col in (10,11):
        packet=bytearray.fromhex(row[col])
        for off in (19,31,43):
            struct.pack_into("<3h",packet,off,-12,-7,base+(delta if col==11 else 0))
        row[col]=packet.hex()


def read(rows, **kw):
    return extract(io.BytesIO(serialize(rows)),stops=True,gate=True,trim=True,**kw)


@contextmanager
def worker(rows, n=2, fifo=True):
    with tempfile.TemporaryDirectory() as root,paired(root) as (log,_,dry):
        log.write_bytes(serialize(rows[:n]))
        endpoint=Path(str(log)+".trim")
        if fifo:
            os.mkfifo(endpoint,0o600)
            fd=os.open(endpoint,os.O_RDONLY|os.O_NONBLOCK)
        else:
            fd=None
        try:
            link=local(root,rows,n+15)
            call="open_current(gate=True,trim=True)"
            assert call in link.argv[-1]
            link.argv[-1]=link.argv[-1].replace(call,f"open_current({root!r},gate=True,trim=True)")
            with link:
                yield log,fd,dry,link
        finally:
            if fd is not None:
                os.close(fd)


class TrimLinkTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ruby"),"Ruby needed for the PBM fixture")
    def test_ruby_usb_log_roundtrip(self):
        src = """
require_relative "test/gyro_d0_test"
require_relative "examples/gyro_d2/gate"
class TrimLog < D0Test
  def run
    @id = 0
    now = 0
    log = Log.new
    data = { "current_layer_key" => "up" }
    IO.pipe do |reader, writer|
      gate = GyroD2::Gate.new(reader, trim: true)
      bridge = GyroD0::Bridge.new(GyroD0.options(["--trim-test"]), gate: gate,
          shared: -> { data }, clock: -> { now }, log: log)
      (-1...12).each do |index|
        start = now + 14000
        32.times do |j|
          now += 14000
          if j == 23 && index >= 0
            writer.puts "T1 #{start} #{now+33000} #{index.even? ? 'R' : 'L'}"
          end
          b = raw(index>=0 && j<27 ? [:right] : []).dup
          [19,31,43].each { |offset| b[offset,6]=[-12,-7,3].pack("s<3") }
          bridge.receive(b)
          now += 1000
          bridge.transmit(b) { |out| out.size }
          bridge.finish
        end
      end
    end
    print log.lines.join
  end
end
TrimLog.new.run
"""
        raw=subprocess.run(["ruby","-e",src],cwd=Path(__file__).resolve().parents[1],
                           check=True,capture_output=True).stdout
        log=io.BytesIO(b"".join(row for row in raw.splitlines(True) if row.startswith(b"D0,")))
        data=extract(log,stops=True,gate=True,trim=True)
        self.assertEqual([e["gate_dir"] for e in data["events"]],["R","L"]*6)
        self.assertEqual(sum(e["count"] for e in data["events"]),96)
        for e in data["events"]:
            self.assertEqual(e["trim_stop_us"]-e["gate_write_us"],15000)

    def test_disjoint_handshakes_held_or_released(self):
        for direction,keep,errors in (("L",True,2),("R",False,0)):
            rows,n=startup(errors) if errors else (records(),2)
            if keep:
                rows[n+17][7]="held"
                rows[n+17][10:12]=rows[n+16][10:12]
                r=rows[n+17].copy()
                r[7]="idle"
                r[10:12]=rows[0][10:12]
                rows.insert(n+18,r)
                for i in range(n+18,len(rows)):
                    rows[i][2]=str(i+1)
                    rows[i][3:5]=[str(int(v)+13000) for v in rows[i][3:5]]
            with worker(rows,n) as (log,fd,dry,link):
                data=link.snapshot(True,taps=True,gate=True,trim=True)
                self.assertEqual(data.get("startup_errors",0),errors)
                append(log,rows[n:n+16])
                with self.assertRaises(ValueError):
                    link.trim(1,direction,1000000)
                held=link.check_held(1)
                expiry=held["reply_us"]+30000
                with self.assertRaises(ValueError):
                    link.gate(1,direction,expiry)
                self.assertTrue(link.check_held(1)["held"])
                sent=link.trim(1,direction,expiry)
                self.assertTrue(sent["queued"])
                self.assertEqual(set(sent),{"index","queued","read_us","reply_us","reason"})
                self.assertEqual(sent["reason"],"queued")
                self.assertEqual(os.read(fd,256),f"T1 {rows[n][3]} {expiry} {direction}\n".encode("ascii"))
                self.assertEqual(os.read(dry,256),b"")
                link.check_held(1)
                with self.assertRaises(ValueError):
                    link.trim(1,direction,expiry)
                mark(rows[n+16],direction)
                append(log,rows[n+16:])
                data=link.snapshot(False)
                self.assertNotIn("D0,",str(data))
                self.assertEqual(data.get("startup_errors",0),errors)
                evt=data["events"][0]
                self.assertEqual(evt["gate_dir"],direction)
                self.assertEqual(evt["gate_read_us"],int(rows[n+16][3]))
                self.assertEqual(evt["gate_write_us"],int(rows[n+16][4]))
                self.assertEqual(evt["trim_stop_us"],int(rows[n+17][4]))
                self.assertEqual(evt["trim_stop_us"]<evt["release_us"],keep)
                self.assertEqual(evt["count"],6)

    def test_explicit_only_and_no_fallback(self):
        rows=records()
        with worker(rows,fifo=False) as (_,_,_,link):
            for flags in (dict(trim=True),dict(taps=True,trim=True),dict(trim=1,gate=True,taps=True)):
                with self.assertRaises(ValueError):
                    link.snapshot(True,**flags)
            with self.assertRaises(ValueError):
                link.snapshot(True,taps=True,gate=True,trim=True)
        for mode,verb in ((True,"GATE"),(False,"TRIM")):
            with worker(rows) as (log,fd,dry,link):
                link.snapshot(True,taps=True,gate=True,trim=mode)
                append(log,rows[2:18])
                ack=link.check_held(1)
                until=ack["reply_us"]+30000
                with self.assertRaises(ValueError):
                    (link.gate if mode else link.trim)(1,"L",until)
                link.process.stdin.write(f"{verb} 1 L {until}\n".encode("ascii"))
                with self.assertRaises(RuntimeError):
                    link.receive(1)
                link.process.wait(timeout=2)
                self.assertEqual(os.read(fd,256),b"")
                self.assertEqual(os.read(dry,256),b"")

    def test_expired_or_released(self):
        for release in (False,True):
            rows=records()
            with worker(rows) as (log,fd,_,link):
                link.snapshot(True,taps=True,gate=True,trim=True)
                append(log,rows[2:18])
                held=link.check_held(1)
                if release:
                    append(log,rows[18:20])
                data=link.trim(1,"R",held["reply_us"]+(30000 if release else 0))
                self.assertFalse(data["queued"])
                self.assertEqual(data["reason"],"not_held" if release else "expired")
                with self.assertRaises(BlockingIOError):
                    os.read(fd,256)

    def test_trim_diagnostics_do_not_retry(self):
        rows=records()
        for reason in ("invalid_log","pending_log","pipe_invalid","pipe_write"):
            with self.subTest(reason=reason),worker(rows) as (log,fd,_,link):
                link.snapshot(True,taps=True,gate=True,trim=True)
                append(log,rows[2:18])
                link.process.stdin.write(b"TRIM 1 R 1000000\n")
                self.assertEqual(link.receive(1)["reason"],"no_ticket")
                held=link.check_held(1)
                expiry=held["reply_us"]+30000
                if reason=="pipe_invalid":
                    Path(str(log)+".trim").chmod(0o640)
                elif reason=="pipe_write":
                    # Remove the only FIFO reader while keeping fd valid for cleanup.
                    with open(os.devnull,"rb") as empty:
                        os.dup2(empty.fileno(),fd)
                else:
                    with log.open("ab") as out:
                        out.write(b"D0,partial" if reason=="pending_log" else b"bad\n")
                data=link.trim(1,"R",expiry)
                self.assertFalse(data["queued"])
                self.assertEqual(data["reason"],reason)
                link.process.stdin.write(f"TRIM 1 R {expiry}\n".encode())
                self.assertEqual(link.receive(1)["reason"],"duplicate")
                if reason!="pipe_write":
                    with self.assertRaises(BlockingIOError):
                        os.read(fd,256)

    def test_link_validates_optional_diagnostic_only_on_trim(self):
        for trim,queued,extra,valid in (
                (True,False,{},True), (True,True,{},True),
                (True,False,{"reason":"unknown"},False), (True,False,{"reason":[]},False),
                (True,False,{"reason":"queued"},False), (True,True,{"reason":"expired"},False),
                (False,True,{"reason":"queued"},False), (False,False,{"reason":"not_held"},False)):
            link=Link([])
            link._gate=True
            link._trim=trim
            link._ticket=1
            link.process=MagicMock()
            result=dict(index=1,queued=queued,read_us=1000,reply_us=1001,**extra)
            link.receive=MagicMock(return_value=result)
            call=link.trim if trim else link.gate
            if valid:
                self.assertEqual(call(1,"R",30000),result)
            else:
                with self.assertRaises(ValueError):
                    call(1,"R",30000)

    def test_orphan_wrong_direction_and_late_writes(self):
        for issue in ("orphan","opposite","late"):
            rows=records()
            with worker(rows) as (log,fd,_,link):
                link.snapshot(True,taps=True,gate=True,trim=True)
                append(log,rows[2:18])
                held=link.check_held(1)
                if issue!="orphan":
                    self.assertTrue(link.trim(1,"R",held["reply_us"]+(5000 if issue=="late" else 30000))["queued"])
                mark(rows[18],"L" if issue=="opposite" else "R")
                append(log,rows[18:])
                with self.assertRaises(ValueError):
                    link.snapshot(False)

    def test_imu_and_quiet(self):
        for direction,base in (("R",11),("L",-11),("L",39),("R",-39)):
            rows=records()
            mark(rows[18],direction,base)
            self.assertEqual(read(rows)["events"][0]["gate_dir"],direction)
        for direction,base in (("R",12),("L",-12),("L",40),("R",-40)):
            rows=records()
            mark(rows[18],direction,base)
            with self.assertRaises(ValueError):
                read(rows)
        for off in (13,19,21,23,25,31,33,35,37,43,45,47):
            rows=records()
            mark(rows[18])
            out=bytearray.fromhex(rows[18][11])
            out[off]^=1
            rows[18][11]=out.hex()
            with self.subTest(off=off),self.assertRaises(ValueError):
                read(rows)

    def test_no_mixed_duplicate_or_lingering_step(self):
        for issue in ("mixed","double","tag","delta","retry","lost stop","bad stop","holds IMU","initial"):
            rows=records()
            mark(rows[18])
            if issue=="mixed":
                rows[18][7]="gate_r"
                rows[18][9]="0"
                rows[18][10:12]=rows[17][10:12]
            if issue=="double": mark(rows[17])
            if issue=="tag": rows[18].append("C01.7")
            if issue=="delta": rows[18][9]="60"
            if issue=="retry": rows[18][13:16]=["2","Errno::EAGAIN","recovered"]
            if issue=="lost stop": rows=rows[:19]
            if issue=="bad stop": rows[19][6]="error"
            if issue=="holds IMU": rows[19][11]=rows[18][11]
            if issue=="initial": mark(rows[8])
            with self.subTest(issue=issue),self.assertRaises(ValueError):
                read(rows)
        rows=records()
        mark(rows[18])
        for gate in (False,True):
            with self.assertRaises(ValueError):
                extract(io.BytesIO(serialize(rows)),stops=True,gate=gate)
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows)),stops=True,trim=True)


if __name__=="__main__":
    unittest.main()
