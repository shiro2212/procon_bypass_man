"""Read-only clock pairing from simulated D0 logs. No hardware, SSH or PBM service."""
import io
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "gyro_d1"))
from pi_times import extract, open_current

ORDER = (1, 2, 9, 10, 11, 12)*2


def fixture():
    rows = []
    def emit(event, gz=0, tag=None, delta=15000):
        seq = len(rows)+1
        t = (int(rows[-1][3]) if rows else 1000000)+delta
        raw = bytearray(49)
        raw[0], raw[1] = 0x30, seq % 256
        for i in (13,25,37):
            struct.pack_into("<6h",raw,i,seq,-200,4078,-50,11,12)
        out = bytearray(raw)
        if event in ("start","active","timeout","held"):
            raw[5] |= 4
        for i in (23,35,47):
            struct.pack_into("<h",out,i,12+gz)
        record = ["D0","aa0123456789abcd",str(seq),str(t),str(t+870),"49","ok",event,
                  "0",str(gz),raw.hex(),out.hex(),"0","1","-","direct"]
        if tag:
            record.append(tag)
        rows.append(record)
    emit("idle")
    emit("idle")
    for i,trial in enumerate(ORDER):
        n = 12 if trial > 10 else 6
        # Deliberate time-limited first pulse of only 3 reports.
        if not i:
            n = 3
        gz = (240 if trial in (9,10) else 160)*(-1 if trial%2 else 1)
        for step in range(n):
            emit("active" if step else "start",gz,"C%02d.%d"%(trial,step+1),30000 if not i else 15000)
        emit("timeout",delta=30000 if not i else 15000)
        emit("held")
        emit("idle")
    return rows


def serialize(rows):
    return "".join(",".join(row)+"\n" for row in rows).encode("ascii")


class PiTimesTest(unittest.TestCase):
    def test_open_current_pins_file_and_rewinds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stale = root/"d0-oldolder"
            stale.write_bytes(b"not a session\n")
            os.utime(stale, (10,10))
            rows = fixture()
            current = root/"d0-Aa1234Bz"
            current.write_bytes(serialize(rows[:2]))
            (root/"d0-WrongLength").write_bytes(b"wrong")
            (root/"d0-xxxxxxxx").symlink_to(stale)
            (root/"d0-12345678").mkdir()
            with open_current(root) as stream:
                self.assertTrue(stream.seekable())
                self.assertFalse(stream.writable())
                self.assertEqual(extract(stream,initial=True),
                                 {"events":[],"idle_errors":0,"last_us":1030000})
                with current.open("ab") as f:
                    f.write(serialize(rows[2:])+b"D0,aa01")
                current.rename(root/"d0-different")
                current.write_bytes(b"wrong\n")
                result = extract(stream)
                self.assertEqual([e["trial"] for e in result["events"]],list(ORDER))
                self.assertEqual(result["events"][0],
                                 {"trial":1,"read_us":1060000,"write_us":1060870,"count":3})
                self.assertEqual(set(result),{"events","last_us","idle_errors"})
                self.assertEqual(result["last_us"],int(rows[-1][3]))
                with self.assertRaises(ValueError):
                    extract(stream,initial=True)

    def test_empty_and_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ValueError):
                open_current(root)
            real = root/"elsewhere"
            real.mkdir()
            (real/"d0-Aa1234Bz").write_bytes(serialize(fixture()))
            link = root/"d0-xxxxxxxx"
            link.symlink_to(real)
            with self.assertRaises(ValueError):
                open_current(link)
            with self.assertRaises(ValueError):
                open_current(root)

    def test_idle_timeout_and_recovered(self):
        rows = fixture()
        rows[0][5:7] = ["-1","error"]
        rows[0][14:16] = ["IO::EAGAINWaitWritable","timeout"]
        rows[2][13:16] = ["2","IO::EAGAINWaitWritable","recovered"]
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows[:1])),initial=True)
        result = extract(io.StringIO(serialize(rows).decode()))
        self.assertEqual(result["idle_errors"],1)
        self.assertEqual(len(result["events"]),12)

    def test_malformed(self):
        for i,j,bad in [(1,0,"E0"),(1,1,"0"*16),(0,2,"2"),(1,3,"0"),
                        (1,4,"5"),(1,5,"48"),(1,7,"manual"),(1,12,"1"),(2,7,"active"),
                        (3,9,"0"),(2,16,"C03.1"),(4,16,"C01.1"),(4,8,"160"),(5,7,"held"),
                        (6,7,"conflict"),(7,7,"release"),(9,13,"4"),(-1,10,"no"),(-1,6,"error")]:
            with self.subTest(row=i,column=j):
                rows = fixture()
                rows[i][j] = bad
                with self.assertRaises(ValueError):
                    extract(io.BytesIO(serialize(rows)))
        rows = fixture()
        data = serialize(rows)
        # An impossible timeout cannot explain a short pulse.
        rows[5][3:5] = [str(int(x)-5000) for x in rows[5][3:5]]
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows)))
        rows = fixture()
        for payload in (b"", b"D0,tid", data+b"X", data+b"\n",data[:-8],data+b"x"*513,
                        serialize(rows[:-1]),serialize(rows[1:]),data+data):
            with self.assertRaises(ValueError):
                extract(io.BytesIO(payload))
        for i in (23,35,47):
            rows = fixture()
            out = bytearray.fromhex(rows[3][11])
            out[i] ^= 1
            rows[3][11] = out.hex()
            with self.assertRaises(ValueError):
                extract(io.BytesIO(serialize(rows)))

    def test_extra_and_failed(self):
        rows = fixture()
        last = rows[-1].copy()
        last[2:5] = [str(int(last[2])+1),str(int(last[3])+15000),str(int(last[4])+15000)]
        last[7] = "held"
        last[10] = rows[2][10]
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows+[last])))
        rows[3][5:7] = ["-1","error"]
        rows[3][14:16] = ["IO::EAGAINWaitWritable","timeout"]
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows)))

    def test_stop_times_and_invalid_termination(self):
        rows = fixture()
        self.assertEqual(extract(io.BytesIO(serialize(rows[:2])),initial=True,stops=True),
                         {"events":[],"idle_errors":0,"last_us":1030000})
        data = extract(io.BytesIO(serialize(rows)),stops=True)
        self.assertEqual(data["last_us"],int(rows[-1][3]))
        self.assertEqual(data["events"][0],dict(trial=1,read_us=1060000,write_us=1060870,
                         count=3,last_us=1120870,stop_us=1150870,release_read_us=1180000,
                         release_us=1180870,end="timeout"))
        # Partial timeout can use 2 reports if 90 ms really elapsed.
        short = fixture()
        del short[4]
        for seq,row in enumerate(short,1):
            row[2] = str(seq)
        short[3][3:5] = ["1105000","1105870"]
        stream = io.BytesIO(serialize(short))
        self.assertEqual(extract(stream,stops=True)["events"][0]["count"],2)
        with self.assertRaises(ValueError):
            extract(stream)
        for row,col,value in ((5,7,"release"),(6,7,"active"),(7,7,"held"),(3,16,"C02.2"),
                              (5,9,"-160"),(6,8,"160"),(7,9,"-160"),(7,6,"short")):
            with self.subTest(row=row,col=col):
                bad = fixture()
                bad[row][col] = value
                with self.assertRaises(ValueError):
                    extract(io.BytesIO(serialize(bad)),stops=True)
        for idx in (5,6,7):  # timeout, held, first physical up after timeout
            rows = fixture()
            rows[idx][11] = rows[2][11]
            with self.assertRaises(ValueError):
                extract(io.BytesIO(serialize(rows)),stops=True)
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(fixture()[:-1])),stops=True)

    def bridge(self, durations):
        script = """
require_relative 'test/gyro_d0_test'
class TimesTest < D0Test
  def run
    @now = @id = 0
    shared = {'current_layer_key'=>'up'}
    log = Log.new
    bridge = GyroD0::Bridge.new(GyroD0.options(['--horizontal']), clock: -> { @now },
                                shared: -> { shared }, log: log)
    buttons = ARGV.flat_map { |n| [true]*Integer(n) + [false]*7 }
    ([false]*5 + buttons).each do |pressed|
      @now += 14000
      report = raw(pressed ? [:right] : [])
      bridge.receive(report)
      @now += 1000
      bridge.transmit(report) { |packet| packet.bytesize }
      bridge.finish
    end
    print log.lines.join
  end
end
TimesTest.new.run
"""
        out = subprocess.run(["ruby","-e",script,*map(str,durations)],cwd=ROOT,capture_output=True,check=True)
        return io.BytesIO(b"".join(x for x in out.stdout.splitlines(True) if x.startswith(b"D0,")))

    @unittest.skipUnless(shutil.which("ruby"),"Ruby not installed")
    def test_real_bridge(self):
        stream = self.bridge([27]*12)
        result = extract(stream)
        self.assertEqual([e["trial"] for e in result["events"]],list(ORDER))
        self.assertEqual([e["count"] for e in result["events"]],[6,6,6,6,12,12]*2)
        self.assertEqual([e["read_us"] for e in result["events"]],[89000+i*510000 for i in range(12)])
        self.assertEqual([e["write_us"] for e in result["events"]],[90000+i*510000 for i in range(12)])


    @unittest.skipUnless(shutil.which("ruby"),"Ruby not installed")
    def test_mixed_bridge_stops(self):
        for holds in ([6,8,7,6,12,27]*2, [1,2,3,4,6,14]*2):
            stream = self.bridge(holds)
            result = extract(stream,stops=True)
            start = 90000
            self.assertEqual(len(result["events"]),12)
            for event,trial,n in zip(result["events"],ORDER,holds):
                limit = 12 if trial>10 else 6
                count = min(n,limit)
                self.assertEqual(event,dict(trial=trial,read_us=start-1000,write_us=start,
                                            count=count,last_us=start+(count-1)*15000,
                                            stop_us=start+count*15000,release_read_us=start+n*15000-1000,
                                            release_us=start+n*15000,
                                            end="release" if n<=limit else "timeout"))
                start += (n+7)*15000
            if holds[0] == 6:
                self.assertEqual(sum(e['count'] for e in extract(stream)['events']),96)
            else:
                with self.assertRaises(ValueError):
                    extract(stream)
                # The one-report tap must still have a clean release IMU.
                lines = [line.split(",") for line in stream.getvalue().decode().splitlines()]
                self.assertEqual(lines[6][7],"release")
                lines[6][11] = lines[5][11]
                with self.assertRaises(ValueError):
                    extract(io.BytesIO(serialize(lines)),stops=True)


if __name__ == "__main__":
    unittest.main()
