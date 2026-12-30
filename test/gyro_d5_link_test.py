"""Exercise the Mac wire and the exact foreground relay locally. No SSH."""
import os
from pathlib import Path
import select
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

examples = Path(__file__).resolve().parents[1]/"examples"
sys.path[:0] = [str(examples/d) for d in ("gyro_d1","gyro_d2","gyro_d5")]
import link
from relay import Relay


class WireTest(unittest.TestCase):
    def test_remote_program_clock_attach_and_initial_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"pbm-gyro-logs"
            root.mkdir()
            log = root/"d0-abc12345"
            fifo = str(log)+".follow"
            os.mkfifo(fifo,0o600)
            os.chmod(fifo,0o600)
            fd = os.open(fifo,os.O_RDONLY|os.O_NONBLOCK)
            self.addCleanup(os.close,fd)
            wire = link.FollowLink("test@offline")
            # Only the isolated local interpreter. The worker sees a blank test HOME.
            wire.link.argv = [sys.executable,"-I","-B","-u","-c",link.worker_source()]
            with patch.dict(os.environ,HOME=folder),wire:
                packet = "30"+"00"*48
                t = time.monotonic_ns()//1000
                with log.open("w") as stream:
                    for seq in range(1,31):
                        read = t-(30-seq)*15000
                        stream.write(f"D0,session,{seq},{read},{read},49,ok,idle,0,0,{packet},{packet},0,1,-,direct\n")
                wire.attach()
                start = time.monotonic()
                self.assertEqual(wire.grant(1,start,20),"wait")
                self.assertTrue(select.select([wire.link.process.stdout],[],[],1)[0])
                wire.poll()
                self.assertIsNone(wire.pending)
                line = os.read(fd,512)
                self.assertRegex(line,rb"^F1 1 1 \d+ 0\n$")
                self.assertLessEqual(int(line.split()[3]),int((start+.050)*1e6))

    def setUp(self):
        self.wire = w = link.FollowLink("test@offline")
        w.link.process = Mock()
        w.link.process.poll.return_value = None
        w.link.process.stdout.read.return_value = None
        w.probe = w.bound = (1000000000,1000000000,1000000000,1000000001)

    @patch("link.os.write")
    @patch("link.time.monotonic",return_value=1.1)
    def test_expired_frame_no_send_no_arbitrary_strength(self,clock,write):
        for received,gz in [(1.01,20),(1.12,0),(1.09,21),(1.09,-60),(1.09,True)]:
            self.assertEqual(self.wire.grant(1,received,gz),"stop")
        write.assert_not_called()

    @patch("link.time.monotonic_ns",return_value=1100000000)
    @patch("link.time.monotonic",return_value=1.1)
    def test_waits_for_complete_ack_and_press_and_never_queues(self,*args):
        w = self.wire
        packets = []
        def collect(fd,data):
            packets.append(data)
            return len(data)
        with patch("link.os.write",side_effect=collect):
            w.grant(1,1.07,20)
            w.grant(1,1.08,20)
            self.assertEqual(len(packets),1)
            w.link.process.stdout.read.side_effect = [b'[1,1,"pr', b'ess",1098000000]\n',
                                                      b'[1,2,"hold",1099000000]\n',b'[1,3,"stop",1099999999]\n']
            w.poll()
            self.assertIsNotNone(w.pending)
            self.assertEqual(w.grant(1,1.08,20),"press")
            self.assertEqual(w.grant(1,1.09,-20),"hold")
            self.assertEqual(w.grant(1,1.10,20),"stop")
        self.assertEqual([int(p.split()[4]) for p in packets],[0,0,-20])

    @patch("link.time.monotonic",return_value=1.1)
    def test_abandoned_or_mismatched_reply_is_fatal(self,*args):
        w = self.wire
        w.pending = (1,2,.99)
        with self.assertRaises(TimeoutError):
            w.poll()
        w.pending = (1,2,1.099)
        w.link.process.stdout.read.return_value = b'[1,1,"hold",1099000000]\n'
        with self.assertRaises(ValueError):
            w.poll()

    def test_relay_rejects_invalid_lines_before_any_io(self):
        for line in (b"F1 1 1 120 21\n",b"F1 1 1 123 -20 20\n",b"F1 0 1 10 0\n",
                     b"F1 1 1 1 0\nF1 1 2 20 -20\n",b"P1 1 1 0 0 0\n"):
            with self.assertRaises(ValueError):
                Relay.accept(None,line)


if __name__=="__main__":
    unittest.main()
