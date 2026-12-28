"""Dry-run gate protocol on local synthetic logs and private temporary FIFOs."""
from contextlib import closing, contextmanager
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from gyro_d2_ack_test import records as fixture
from gyro_d1_latency_test import local_command
from gyro_d1_pi_times_test import serialize
from latency_link import Link
from pi_times import HeldReader, extract, open_current


def append(log, rows):
    with log.open("ab") as out:
        out.write(serialize(rows))


def records():
    rows=fixture()
    rows[10:10]=[rows[9].copy() for _ in range(9)]
    for i,r in enumerate(rows,1):
        t=1000000+13000*i
        r[2:5]=[str(i),str(t),str(t+900)]
    return rows


@contextmanager
def paired(root):
    log = Path(root)/"d0-0123abcd"
    pipe = Path(str(log)+".gate")
    log.write_bytes(serialize(records()[:2]))
    os.mkfifo(pipe,0o600)
    fd = os.open(pipe,os.O_RDONLY|os.O_NONBLOCK)
    try:
        yield log,pipe,fd
    finally:
        os.close(fd)


def local(root, rows, check_at=17):
    argv = local_command()
    src = argv[-1].replace("stream = open_current()",f"stream = open_current({root!r})")
    src = src.replace("open_current(gate=True)",f"open_current({root!r},gate=True)")
    # Use simulated Pi time, including a final completed marker. No sleeps.
    check = int(rows[check_at][4])+1500
    end = int(rows[-1][4])+5000
    argv[-1] = src.replace("time.monotonic_ns()",
                            f'(({end} if prompt==b"END\\n" else {check})*1000)')
    return Link(argv)


@contextmanager
def ready(root):
    with paired(root) as (log,pipe,fd):
        stream,gate = open_current(root,gate=True)
        with stream, closing(gate):
            cursor = HeldReader(stream,gate=True)
            extract(stream,initial=True,stops=True,cursor=cursor,gate=True)
            rows=records()
            append(log,rows[2:18])
            ts=int(rows[17][4])+100
            gate.observe(cursor.check(1,ts,lambda:ts+100))
            yield log,pipe,fd,gate,cursor,ts+200,rows


class ForwardTest(unittest.TestCase):
    def test_local_worker_measurement(self):
        for direction in ("L","R"):
            with self.subTest(direction=direction), tempfile.TemporaryDirectory() as d, paired(d) as (log,pipe,fd):
                rows=records()
                with local(d,rows) as link:
                    self.assertEqual(link.snapshot(True,taps=True,gate=True)["events"],[])
                    append(log,rows[2:18])
                    with self.assertRaises(ValueError):
                        link.gate(1,direction,1200000)
                    held=link.check_held(1)
                    self.assertTrue(held["held"])
                    expiry=held["reply_us"]+50000
                    out=link.gate(1,direction,expiry)
                    self.assertEqual(out,dict(index=1,queued=True,read_us=held["reply_us"],
                                               reply_us=held["reply_us"]))
                    expect=f'G1 {rows[2][3]} {expiry} {direction}\n'.encode("ascii")
                    self.assertEqual(os.read(fd,256),expect)
                    with self.assertRaises(ValueError):
                        link.gate(1,direction,expiry)
                    # Even a repeated query at the wire level cannot resend.
                    link.process.stdin.write(b"HELD 1\n")
                    self.assertTrue(link.receive(1)["held"])
                    link.process.stdin.write(f"GATE 1 L {expiry}\n".encode("ascii"))
                    self.assertFalse(link.receive(1)["queued"])
                    with self.assertRaises(BlockingIOError):
                        os.read(fd,256)
                    rows[18][7]="gate_"+direction.lower()
                    append(log,rows[18:])
                    data=link.snapshot(False)
                    self.assertNotIn("D0,",str(data))
                    e=data["events"][0]
                    self.assertEqual(e["gate_dir"],direction)
                    self.assertEqual(e["gate_read_us"],int(rows[18][3]))
                    self.assertEqual(e["gate_write_us"],int(rows[18][4]))
                    self.assertTrue(all("gate_dir" not in r for r in data["events"][1:]))

    def test_link_denies_without_gates(self):
        with tempfile.TemporaryDirectory() as d:
            rows=records()
            log=Path(d)/"d0-0123abcd"
            log.write_bytes(serialize(rows[:2]))
            with local(d,rows) as link:
                with self.assertRaises(ValueError):
                    link.snapshot(True,gate=True)
                link.snapshot(True,taps=True)
                append(log,rows[2:18])
                ack=link.check_held(1)
                self.assertTrue(ack["held"])
                with self.assertRaises(ValueError):
                    link.gate(1,"L",ack["reply_us"]+40000)
                append(log,rows[18:])
                self.assertEqual(len(link.snapshot(False)["events"]),12)
            self.assertEqual(list(Path(d).iterdir()),[log])

    def test_endpoint_validation(self):
        for kind in ("missing","file","symlink","permission","no reader","hard link"):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
                log=Path(d)/"d0-0123abcd"
                log.write_bytes(b"example")
                pipe=Path(str(log)+".gate")
                if kind=="file": pipe.write_bytes(b"example")
                if kind=="symlink": pipe.symlink_to(log)
                if kind in ("permission","no reader","hard link"):
                    os.mkfifo(pipe,0o600)
                    if kind=="permission":
                        pipe.chmod(0o640)
                    if kind=="hard link":
                        os.link(pipe,Path(d)/"second")
                with self.assertRaises(ValueError):
                    open_current(d,gate=True)
                self.assertEqual(log.read_bytes(),b"example")
                if kind=="file": self.assertEqual(pipe.read_bytes(),b"example")
                if kind=="missing": self.assertFalse(pipe.exists())
        with tempfile.TemporaryDirectory() as d,paired(d):
            with patch("pi_times.os.geteuid",return_value=os.geteuid()+1):
                with self.assertRaises(ValueError):
                    open_current(d,gate=True)

    def test_gate_refusals_and_recheck(self):
        for kind in ("replace log","replace pipe","permissions","expired","over budget",
                     "stale","during check","release","conflict","unfinished","wrong index","no ticket"):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d,ready(d) as record:
                log,pipe,fd,gate,cursor,now,rows=record
                when=now+15000
                expiry=now+45000
                clock=lambda:when+100
                if kind=="replace log":
                    log.rename(Path(d)/"new")
                    log.write_bytes(serialize(rows[:18]))
                if kind=="replace pipe":
                    pipe.unlink()
                    pipe.write_bytes(b"do not touch")
                if kind=="permissions":
                    pipe.chmod(0o640)
                if kind=="expired": expiry=when
                if kind=="over budget": expiry=now+50001
                if kind=="stale": when=now+41000
                if kind=="during check": clock=lambda:expiry
                if kind=="release": append(log,rows[18:20])
                if kind=="conflict":
                    raw=bytearray.fromhex(rows[18][10])
                    raw[3]=1
                    rows[18][10]=raw.hex()
                    append(log,rows[18:19])
                if kind=="unfinished":
                    with log.open("ab") as f:
                        f.write(b"D0,partial")
                if kind=="no ticket": gate.ticket=None
                idx=2 if kind=="wrong index" else 1
                with patch("pi_times.os.write") as write:
                    self.assertFalse(gate.forward(cursor,idx,"R",expiry,when,clock)["queued"])
                    write.assert_not_called()
                self.assertIsNone(gate.ticket)
                if kind=="replace pipe":
                    self.assertEqual(pipe.read_bytes(),b"do not touch")

    def test_one_write_backpressure(self):
        for problem in (BlockingIOError,BrokenPipeError):
            with tempfile.TemporaryDirectory() as d,ready(d) as record:
                _,_,_,gate,cursor,now,_=record
                with patch("pi_times.os.write",side_effect=problem) as write:
                    for i in range(2):
                        gate.observe(cursor.check(1,now,lambda:now))
                        self.assertFalse(gate.forward(cursor,1,"R",now+1000,now,lambda:now)["queued"])
                    write.assert_called_once()

    def test_end_markers(self):
        for error in ("tag","imu","button","prior conflict","repeat","not held","unknown","too early","too long"):
            rows=records()
            rows[18][7]="gate_l"
            if error=="tag": rows[18].append("C01.7")
            if error=="imu":
                out=bytearray.fromhex(rows[18][11])
                out[20]^=1
                rows[18][11]=out.hex()
            if error in ("button","prior conflict"):
                index=18 if error=="button" else 3
                raw=bytearray.fromhex(rows[index][10])
                raw[3]=8
                rows[index][10]=raw.hex()
            if error=="repeat":
                rows[17][7]="gate_r"
            if error=="too early":
                rows[18][7]="held"
                rows[10][7]="gate_l"
            if error=="too long":
                rows[18][4]=str(int(rows[18][3])+10001)
            if error=="not held": rows[8][7]="gate_r"
            if error=="unknown": rows[18][7]="gate_z"
            with self.subTest(error=error),self.assertRaises(ValueError):
                extract(io.BytesIO(serialize(rows)),stops=True,gate=True)
        rows=records()
        rows[18][7]="gate_r"
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows)),stops=True)
        with tempfile.TemporaryDirectory() as d,ready(d) as record:
            _,_,_,gate,_,now,_=record
            events=extract(io.BytesIO(serialize(rows)),stops=True,gate=True)["events"]
            for value in (None,("L",now,now+30000),("R",now,now+1000),("R",now+25000,now+45000)):
                if value:
                    gate.queued[1]=value
                with self.assertRaises(ValueError):
                    gate.verify_markers(events)

    def test_arguments_and_invalid_reply(self):
        link=Link([])
        link._gate=True
        link.process=MagicMock()
        for args in ((True,"L",4),(2,"L",4),(1,"R\nEND",4),(1,"",4),(1,"L",True),
                     (1,"R",0),(1,"L",2**63)):
            link._ticket=1
            with self.assertRaises(ValueError):
                link.gate(*args)
        link.process.stdin.write.assert_not_called()
        response=dict(index=1,queued=True,read_us=1000,reply_us=1100)
        for override in (dict(extra=1),dict(queued=1),dict(index=True),dict(read_us=1200),dict(reply_us=100),
                         dict(read_us=0),dict(read_us=True),dict(read_us=1500,reply_us=1501)):
            link._ticket=1
            link._attempted.clear()
            link.receive=MagicMock(return_value=dict(response,**override))
            with self.assertRaises(ValueError):
                link.gate(1,"R",1500)


def startup(errors=1, successes=51, period=20000):
    rows=records()
    prefix=[rows[0].copy() for _ in range(errors+successes)]
    for i,row in enumerate(prefix[:errors]):
        row[5:7]=["-1","error"]
        row[14:16]=[("IO::EAGAINWaitWritable","Errno::EAGAIN","Errno::EWOULDBLOCK")[i%3],"timeout"]
    prefix[-1][7]="gate_ready"
    full=prefix+rows[2:]
    n=len(prefix)
    for i,row in enumerate(full):
        read=1000000+period*min(i,n-1)+13000*max(0,i-n+1)
        row[2:5]=[str(i+1),str(read),str(read+900)]
    return full,n


class StartupTest(unittest.TestCase):
    def test_cold_imu_before_first_timeout(self):
        for event in ("imu","gap","stale"):
            rows,n=startup(1,57)
            rows[0][5:7],rows[6][5:7]=rows[6][5:7],rows[0][5:7]
            rows[0][14:16],rows[6][14:16]=rows[6][14:16],rows[0][14:16]
            rows[0][7]=event
            data=extract(io.BytesIO(serialize(rows)),stops=True,gate=True,gate_cutoff=n)
            self.assertEqual(data["startup_errors"],1)
            for col,byte in ((10,5),(11,5),(11,13)):
                old=rows[0][col]
                raw=bytearray.fromhex(old)
                raw[byte]^=4
                rows[0][col]=raw.hex()
                with self.assertRaises(ValueError):
                    extract(io.BytesIO(serialize(rows)),stops=True,gate=True,gate_cutoff=n)
                rows[0][col]=old

    def test_gate_worker_recovered_snapshot_and_end(self):
        rows,n=startup(2)
        with tempfile.TemporaryDirectory() as d,paired(d) as (log,pipe,fd):
            log.write_bytes(serialize(rows[:n]))
            with local(d,rows,n+15) as link:
                first=link.snapshot(True,taps=True,gate=True)
                self.assertEqual((first["idle_errors"],first["startup_errors"]),(2,2))
                append(log,rows[n:n+16])
                ack=link.check_held(1)
                self.assertTrue(ack["held"])
                expiry=ack["reply_us"]+30000
                self.assertTrue(link.gate(1,"L",expiry)["queued"])
                self.assertEqual(os.read(fd,256),f'G1 {rows[n][3]} {expiry} L\n'.encode("ascii"))
                rows[n+16][7]="gate_l"
                append(log,rows[n+16:])
                end=link.snapshot(False)
                self.assertEqual((end["idle_errors"],end["startup_errors"]),(2,2))
                self.assertEqual(end["events"][0]["gate_dir"],"L")

    def test_recovery_and_live_marker(self):
        for faults,count,step in ((1,51,20000),(2,50,21000),(3,51,50000)):
            rows,n=startup(faults,count,step)
            stream=io.BytesIO(serialize(rows[:n]))
            cursor=HeldReader(stream,gate=True)
            first=extract(stream,initial=True,stops=True,cursor=cursor,gate=True)
            self.assertEqual(cursor.initial_sequence,n)
            self.assertEqual(first["idle_errors"],faults)
            self.assertEqual(first["startup_errors"],faults)
            rows[n+16][7]="gate_r"
            stream.seek(0,2)
            stream.write(serialize(rows[n:n+17]))
            now=int(rows[n+16][4])+100
            self.assertTrue(cursor.check(1,now,lambda:now+100)["held"])
            stream.seek(0,2)
            stream.write(serialize(rows[n+17:]))
            end=extract(stream,stops=True,gate=True,gate_cutoff=n)
            self.assertEqual(end["idle_errors"],faults)
            self.assertEqual(end["startup_errors"],faults)
            self.assertEqual(end["events"][0]["gate_dir"],"R")
            with self.assertRaises(ValueError):
                extract(stream,stops=True)

    def test_marker_required_and_cutoff(self):
        rows,n=startup()
        prefix=io.BytesIO(serialize(rows[:n-1]))
        cursor=HeldReader(prefix,gate=True)
        first=extract(prefix,initial=True,stops=True,gate=True,cursor=cursor)
        self.assertNotIn("startup_errors",first)
        self.assertEqual(first["idle_errors"],1)
        prefix.seek(0,2)
        prefix.write(serialize(rows[n-1:n+16]))
        now=int(rows[n+15][4])+100
        self.assertFalse(cursor.check(1,now,lambda:now+100)["held"])
        self.assertTrue(cursor.invalid)
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows)),stops=True,gate=True,gate_cutoff=n-1)
        rows[n-1][7]="idle"
        self.assertNotIn("startup_errors",extract(io.BytesIO(serialize(rows)),stops=True,gate=True))
        rows[n+16][7]="gate_r"
        with self.assertRaises(ValueError):
            extract(io.BytesIO(serialize(rows)),stops=True,gate=True)

    def test_marker_denied(self):
        cases=[startup(*args) for args in ((0,51),(4,51),(1,49,25000),(1,51,19999),(1,51,50001))]
        for i,j,value in ((0,14,"unknown"),(0,15,"limit"),(3,7,"stale"),(4,7,"imu"),
                          (6,7,"gap"),(4,12,"1"),(51,9,"1"),(0,9,"1")):
            rows,n=startup()
            rows[i][j]=value
            cases.append((rows,n))
        rows,n=startup()
        rows[n-1].append("C01.1")
        cases.append((rows,n))
        rows,n=startup(1,52)
        rows[n-2][7]="gate_ready"
        cases.append((rows,n))
        rows,n=startup(1,53)
        rows[n-3][7]="gate_ready"
        rows[n-2][5:7]=rows[0][5:7]
        rows[n-2][14:16]=rows[0][14:16]
        rows[n-1][7]="idle"
        cases.append((rows,n))
        rows,n=startup(1,103)
        rows[0][5:7],rows[51][5:7]=rows[51][5:7],rows[0][5:7]
        rows[0][14:16],rows[51][14:16]=rows[51][14:16],rows[0][14:16]
        cases.append((rows,n))
        for ix,(rows,n) in enumerate(cases):
            for initial in (False,True):
                stream=io.BytesIO(serialize(rows[:n] if initial else rows))
                with self.subTest(i=ix,initial=initial), self.assertRaises(ValueError):
                    extract(stream,initial=initial,stops=True,gate=True)

    def test_new_error_after_clean_snapshot(self):
        rows,n=startup(1,53)
        rows[0][5:7],rows[2][5:7]=rows[2][5:7],rows[0][5:7]
        rows[0][14:16],rows[2][14:16]=rows[2][14:16],rows[0][14:16]
        stream=io.BytesIO(serialize(rows[:2]))
        cursor=HeldReader(stream,gate=True)
        clean=extract(stream,initial=True,stops=True,cursor=cursor,gate=True)
        self.assertNotIn("startup_errors",clean)
        stream.seek(0,2)
        stream.write(serialize(rows[2:]))
        self.assertFalse(cursor.check(1,9999999,lambda:9999999)["held"])
        self.assertTrue(cursor.invalid)
        with self.assertRaises(ValueError):
            extract(stream,stops=True,gate=True,gate_cutoff=2)
        self.assertEqual(extract(stream,stops=True,gate=True,gate_cutoff=n)["startup_errors"],1)


if __name__=="__main__":
    unittest.main()
