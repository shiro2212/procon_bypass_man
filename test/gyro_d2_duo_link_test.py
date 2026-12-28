"""Simulated Pi log, local worker and temporary private DUOS FIFO."""
from contextlib import contextmanager
import io
import os
from pathlib import Path
import tempfile
import unittest

from gyro_d2_ack_test import records
from gyro_d2_trim_link_test import append, mark, paired, serialize
from gyro_d1_latency_test import local_command
from latency_link import Link
from pi_times import DUO_DIR, DUO_TWO, extract


FLAGS = dict(gate=True,trim=True,duo=True)


def fixture():
    rows,starts,positions = [],[],[]
    for row in records():
        if row[7]=="start":
            starts.append(len(rows))
        if row[7]=="held":
            rows.extend(row.copy() for _ in range(9))
            positions.append(len(rows))
            rows.extend(row.copy() for _ in range(2))
        rows.append(row)
    for i,row in enumerate(rows,1):
        t=1000000+i*13000
        row[2:5]=[str(i),str(t),str(t+900)]
    return rows,starts,positions


def mark_second(row, direction):
    mark(row,direction)
    row[7]="duo_"+direction.lower()


def parse(rows,duo=True):
    return extract(io.BytesIO(serialize(rows)),stops=True,gate=True,trim=True,duo=duo)


@contextmanager
def worker(rows,idx,second_delay=14000,create=True):
    with tempfile.TemporaryDirectory() as root,paired(root) as (log,_,dry):
        name=Path(str(log)+".duo")
        fd=None
        if create:
            os.mkfifo(name,0o600)
            fd=os.open(name,os.O_RDONLY|os.O_NONBLOCK)
        try:
            argv=local_command()
            first=int(rows[idx-1][4])+1500
            end=int(rows[-1][4])+900
            initial=int(rows[1][4])+1500
            now=(f'(({initial} if prompt.startswith(b"DUOS") else {end} if prompt==b"END\\n" else '
                 f'{first+second_delay} if prompt.startswith(b"SECOND ") else {first})*1000)')
            call="open_current(gate=True,trim=True,duo=True)"
            assert call in argv[-1]
            argv[-1]=argv[-1].replace(call,f"open_current({root!r},gate=True,trim=True,duo=True)")
            argv[-1]=argv[-1].replace("time.monotonic_ns()",now)
            with Link(argv) as link:
                yield log,fd,dry,link
        finally:
            if fd is not None:
                os.close(fd)


def begin(log,link,rows,index,idx,ttl=35000):
    link.snapshot(True,taps=True,**FLAGS)
    append(log,rows[2:idx])
    ack=link.check_held(index)
    if not ack["held"]:
        raise AssertionError(ack)
    return ack["reply_us"]+ttl


class DuoLinkTest(unittest.TestCase):
    def test_all_indices_and_split_log(self):
        self.assertEqual(DUO_TWO,(2,4,5,7,9,12))
        self.assertEqual(DUO_DIR,"RLLRRL"*2)
        for index,direction in enumerate(DUO_DIR,1):
            rows,starts,positions=fixture()
            idx=positions[index-1]
            start=rows[starts[index-1]][3]
            with self.subTest(index=index),worker(rows,idx) as (log,fd,dry,link):
                expiry=begin(log,link,rows,index,idx)
                self.assertTrue(link.trim(index,direction,expiry)["queued"])
                self.assertEqual(os.read(fd,256),f"F1 {start} {expiry} {direction}\n".encode())
                self.assertEqual(os.read(dry,256),b"")
                mark(rows[idx],direction)
                # Alternate between a still-pending and an already confirmed F1.
                split=idx+(index%2)
                append(log,rows[idx:split])
                if index in DUO_TWO:
                    self.assertTrue(link.second(index,direction,expiry)["queued"])
                    self.assertEqual(os.read(fd,256),f"F2 {start} {expiry} {direction}\n".encode())
                    mark_second(rows[idx+1],direction)
                with self.assertRaises(ValueError):
                    link.second(index,direction,expiry)
                with self.assertRaises(BlockingIOError):
                    os.read(fd,256)
                append(log,rows[split:])
                data=link.snapshot(False)
                self.assertNotIn("D0,",str(data))
                e=data["events"][index-1]
                self.assertEqual(e["gate_dir"],direction)
                self.assertEqual(e["gate_write_us"],int(rows[idx][4]))
                if index in DUO_TWO:
                    self.assertEqual(e["second_read_us"],int(rows[idx+1][3]))
                    self.assertEqual(e["second_write_us"],int(rows[idx+1][4]))
                else:
                    self.assertNotIn("second_write_us",e)
                self.assertEqual(e["trim_stop_us"],int(rows[idx+1+(index in DUO_TWO)][4]))

    def test_disjoint_handshake(self):
        rows,_,positions=fixture()
        with worker(rows,positions[1],create=False) as (log,fd,dry,link):
            for kw in (dict(duo=True),dict(gate=True,duo=True),dict(gate=True,trim=True,duo=1)):
                with self.assertRaises(ValueError):
                    link.snapshot(True,taps=True,**kw)
            with self.assertRaises(ValueError):
                link.snapshot(True,taps=True,**FLAGS)
        with worker(rows,positions[1]) as (log,fd,dry,link):
            expiry=begin(log,link,rows,2,positions[1])
            with self.assertRaises(ValueError):
                link.trim(2,"R",expiry)
            link.process.stdin.write(f"TRIM 2 L {expiry}\n".encode())
            with self.assertRaises(RuntimeError):
                link.receive(1)
            link.process.wait(timeout=2)
            self.assertEqual(os.read(fd,256),b"")

    def test_no_second_on_stale_lost_or_mismatched_grant(self):
        for error in ("expiry","direction","index","clock","released","neutral","truncated","deadline","replaced"):
            rows,_,positions=fixture()
            idx=positions[1]
            with self.subTest(error=error),worker(rows,idx,28000) as (log,fd,_,link):
                expiry=begin(log,link,rows,2,idx,20000 if error=="deadline" else 35000)
                self.assertTrue(link.trim(2,"L",expiry)["queued"])
                os.read(fd,256)
                if error=="clock":
                    link.probes(1)
                if error=="released":
                    rows[idx][7]="idle"
                    rows[idx][10:12]=rows[0][10:12]
                    append(log,rows[idx:idx+1])
                if error=="neutral":
                    mark(rows[idx],"L")
                    append(log,rows[idx:idx+2])
                if error=="truncated":
                    with log.open("ab") as stream:
                        stream.write(b"D0,")
                if error=="replaced":
                    Path(str(log)+".duo").chmod(0o640)
                ix=4 if error=="index" else 2
                direc="R" if error=="direction" else "L"
                when=expiry+1 if error=="expiry" else expiry
                # Bypass client checks here to exercise the remote worker.
                for msg in (f"SECOND {ix} {direc} {when}",f"SECOND 2 L {expiry}"):
                    link.process.stdin.write((msg+"\n").encode())
                    self.assertFalse(link.receive(1)["queued"])
                with self.assertRaises(BlockingIOError):
                    os.read(fd,256)

    def test_second_must_be_adjacent_and_direct(self):
        for error in ("missing first","wrong sign","other direction","different trial","gap",
                      "duplicate","retry","wrong input","imu","wrong mode"):
            rows,_,positions=fixture()
            idx=positions[0 if error=="different trial" else 1]
            direction="R" if error in ("different trial","other direction") else "L"
            if error!="missing first":
                mark(rows[idx],direction)
            mark_second(rows[idx+2 if error=="gap" else idx+1],"R" if error=="wrong sign" else direction)
            if error=="duplicate":
                mark_second(rows[idx+2],direction)
            if error=="retry":
                rows[idx+1][13:16]=["2","Errno::EAGAIN","recovered"]
            if error in ("wrong input","imu"):
                raw=bytearray.fromhex(rows[idx+1][10])
                raw[3 if error=="wrong input" else 23]^=1
                rows[idx+1][10]=raw.hex()
            with self.subTest(error=error),self.assertRaises(ValueError):
                parse(rows,duo=error!="wrong mode")

    def test_unrequested_or_late_second_write(self):
        for mode in ("missed","orphan","late"):
            rows,_,positions=fixture()
            idx=positions[1]
            with self.subTest(mode=mode),worker(rows,idx) as (log,fd,_,link):
                expiry=begin(log,link,rows,2,idx,20000 if mode=="late" else 35000)
                self.assertTrue(link.trim(2,"L",expiry)["queued"])
                if mode!="orphan":
                    self.assertTrue(link.second(2,"L",expiry)["queued"])
                mark(rows[idx],"L")
                if mode!="missed":
                    mark_second(rows[idx+1],"L")
                append(log,rows[idx:])
                if mode=="missed":
                    event=link.snapshot(False)["events"][1]
                    self.assertNotIn("second_write_us",event)
                    self.assertEqual(event["trim_stop_us"],int(rows[idx+1][4]))
                else:
                    with self.assertRaises(ValueError):
                        link.snapshot(False)


if __name__=="__main__":
    unittest.main()
