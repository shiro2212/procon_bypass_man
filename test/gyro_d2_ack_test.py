"""D2 read-only held queries. Only local synthetic D0 records are used."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d1"))
from gyro_d1_latency_test import local_command
from gyro_d1_pi_times_test import fixture, serialize
from latency_link import Link
from pi_times import HeldReader, extract


def records(idles=2):
    rows = fixture()
    extra = [rows[4].copy() for _ in range(3)]
    for i,row in enumerate(extra,4):
        row[-1] = "C01.%d" % i
    rows = [rows[0].copy() for _ in range(idles)] + rows[2:5] + extra + rows[5:]
    for i,r in enumerate(rows,1):
        t = 1000000 + 13000*i
        r[2:5] = [str(i), str(t), str(t+900)]
        for col in (10,11):
            packet = bytearray.fromhex(r[col])
            packet[1] = i % 256
            packet[4] = 128  # grip bit
            packet[6:12] = bytes.fromhex("000880000880")
            r[col] = packet.hex()
    return rows


def append(stream,rows):
    stream.seek(0,2)
    stream.write(serialize(rows))


def begin(rows):
    stream=io.BytesIO(serialize(rows))
    cursor=HeldReader(stream)
    extract(stream,initial=True,stops=True,cursor=cursor)
    return cursor


def query(cursor,last,index=1,age=3000):
    read=int(last[3])+age
    return cursor.check(index,read,lambda:read+100)


class CheckHeldTest(unittest.TestCase):
    def test_incremental_all_trials_and_release(self):
        rows=records()
        cursor=begin(rows[:2])
        n=0
        for row in rows[2:]:
            if row[7]=="start":
                n+=1
            append(cursor.stream,[row])
            r=query(cursor,row,n)
            self.assertEqual(r["seen_us"],int(row[3]))
            if row[7]=="timeout":
                stop=int(row[4])
            held=row[7]=="held"
            self.assertEqual(r["held"],held)
            self.assertEqual(r["stop_us"],stop if held else 0)
            if held:
                self.assertFalse(query(cursor,row,1+n%12)["held"])
                self.assertTrue(query(cursor,row,n)["held"])
        self.assertEqual(n,12)
        self.assertEqual(len(extract(cursor.stream,stops=True)["events"]),12)

    def test_late_samples_and_early_release(self):
        rows=records()
        cursor=begin(rows[:2])
        append(cursor.stream,rows[2:10])
        self.assertTrue(query(cursor,rows[9],age=39900)["held"])
        for age in (39901,50000,-1):
            self.assertFalse(query(cursor,rows[9],age=age)["held"])
        r=rows[10]
        r[2],r[7]="5","release"
        r[3:5]=rows[4][3:5]
        early=begin(rows[:2])
        append(early.stream,rows[2:4]+[r])
        self.assertFalse(query(early,r)["held"])
        self.assertFalse(early.invalid)

    def test_partial_timeout(self):
        rows=records()
        del rows[7]
        for i,r in enumerate(rows):
            r[2]=str(i+1)
            if i>=7:
                r[3:5]=[str(int(v)+20000) for v in r[3:5]]
        cursor=begin(rows[:2])
        append(cursor.stream,rows[2:9])
        self.assertFalse(query(cursor,rows[8])["held"])
        self.assertFalse(cursor.invalid)

    def test_conflicts_and_imu(self):
        for col,offset,value in [(10,3,1),(10,4,1),(10,5,5),(11,5,4),
                                 (10,8,0),(11,9,255),(10,42,0),(10,43,120),
                                 (11,22,128),(11,47,0)]:
            with self.subTest(column=col,offset=offset):
                rows=records()
                packet=bytearray.fromhex(rows[9][col])
                packet[offset]=value
                rows[9][col]=packet.hex()
                if col==10 and offset>=6:
                    out=bytearray.fromhex(rows[9][11])
                    out[offset]=value
                    rows[9][11]=out.hex()
                cursor=begin(rows[:2])
                append(cursor.stream,rows[2:10])
                self.assertFalse(query(cursor,rows[9])["held"])
        for col,value in ((1,"0000000000000000"),(2,"14"),(6,"error"),(7,"manual"),
                          (7,"conflict"),(7,"imu"),(12,"1")):
            rows=records()
            rows[9][col]=value
            cursor=begin(rows[:2])
            append(cursor.stream,rows[2:10])
            self.assertFalse(query(cursor,rows[9])["held"])

    def test_incomplete_append_and_truncation(self):
        rows=records()
        cursor=begin(rows[:2])
        append(cursor.stream,rows[2:10])
        part=serialize([rows[10]])
        cursor.stream.write(part[:5])
        self.assertFalse(query(cursor,rows[9])["held"])
        cursor.stream.write(part[5:])
        self.assertFalse(query(cursor,rows[10])["held"])
        self.assertFalse(cursor.invalid)
        cursor.stream.truncate(20)
        self.assertFalse(query(cursor,rows[10])["held"])
        self.assertTrue(cursor.invalid)

    def test_append_during_scan(self):
        rows=records()
        for release in (False,True):
            cursor=begin(rows[:2])
            append(cursor.stream,rows[2:9])
            stream=cursor.stream
            seek=stream.seek
            def catch_up(offset,whence=0):
                if whence==2 and cursor.seq==9 and seek(0,2)==cursor.offset:
                    stream.write(serialize(rows[9:11 if release else 10]))
                return seek(offset,whence)
            with unittest.mock.patch.object(stream,"seek",side_effect=catch_up):
                r=cursor.check(1,int(rows[8][4]),lambda:int(rows[10][4])+100)
                self.assertGreater(r["seen_us"],r["read_us"])
                self.assertEqual(r["held"],not release)
                self.assertEqual(r["stop_us"],0 if release else int(rows[8][4]))

    def test_long_prefix_is_not_replayed(self):
        rows=records(10000)
        cursor=begin(rows[:10000])
        offset=cursor.offset
        append(cursor.stream,rows[10000:10008])
        with unittest.mock.patch.object(cursor.stream,"readline",wraps=cursor.stream.readline) as read:
            self.assertTrue(query(cursor,rows[10007])["held"])
            self.assertEqual(read.call_count,8)
            self.assertTrue(query(cursor,rows[10007])["held"])
            self.assertEqual(read.call_count,8)
        self.assertGreater(offset,2000000)
        cursor.stream.write(b"x"*(512*1024+1))
        self.assertFalse(query(cursor,rows[10007])["held"])
        self.assertTrue(cursor.invalid)

    def test_ssh_worker_and_end(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"d0-0123abcd"
            argv=local_command()
            argv[-1]=argv[-1].replace("stream = open_current()",f"stream = open_current({d!r})")
            # Drive this local child from synthetic input timestamps. Scheduler
            # pauses must not age the fixture past the real 40 ms guard.
            argv[-1] = ("from pathlib import Path\n"
                        f"def synthetic_ns():\n    return (int(Path({str(path)!r}).read_bytes()"
                        ".splitlines()[-1].split(b',')[4])+2100)*1000\n"
                        + argv[-1].replace("time.monotonic_ns()", "synthetic_ns()"))
            rows=records()
            with Link(argv) as link:
                with self.assertRaises(ValueError):
                    link.check_held(1)
                base=1_000_000
                for i,row in enumerate(rows):
                    t=base+1000*i
                    row[3:5]=[str(t),str(t+900)]
                path.write_bytes(serialize(rows[:2]))
                link.snapshot(True,taps=True)
                for invalid in (0,13,True,2.0,"1\nEND"):
                    with self.assertRaises(ValueError):
                        link.check_held(invalid)
                with path.open("ab") as f:
                    f.write(serialize(rows[2:10]))
                result=link.check_held(1)
                self.assertTrue(result["held"])
                self.assertEqual(result["reply_us"]-result["seen_us"],3000)
                self.assertEqual(result["stop_us"],int(rows[8][4]))
                self.assertEqual(set(result),{"index","held","seen_us","stop_us","read_us","reply_us"})
                with path.open("ab") as f:
                    f.write(serialize([rows[10]]))
                self.assertFalse(link.check_held(1)["held"])
                self.assertEqual(len(link.probes(2)),2)
                with path.open("ab") as f:
                    f.write(serialize(rows[11:]))

                self.assertEqual(len(link.snapshot(False)["events"]),12)

    def test_reply_validation(self):
        link=Link([])
        link._taps=True
        link.process=MagicMock()
        data=dict(index=1,held=True,seen_us=1234,stop_us=1000,read_us=2000,reply_us=2100)
        for k,v in [("index",2),("held",1),("held",False),("seen_us",3000),
                    ("stop_us",0),("reply_us",1900),("reply_us",50000),("extra",0)]:
            link.receive=MagicMock(return_value=dict(data,**{k:v}))
            with self.assertRaises(ValueError):
                link.check_held(1)


if __name__=="__main__":
    unittest.main()
