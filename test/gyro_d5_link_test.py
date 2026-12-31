"""Exercise the Mac wire and the exact foreground relay locally. No SSH."""
import io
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
import relay
from relay import Relay


class AttachTest(unittest.TestCase):
    @staticmethod
    def record(seq,event="idle",down=False):
        stamp = seq*15000
        raw = bytearray(49)
        raw[0],raw[5] = 48,4 if down else 0
        packet = raw.hex()
        return f"D0,session,{seq},{stamp},{stamp},49,ok,{event},0,0,{packet},{packet},0,1,-,direct\n".encode()

    def setUp(self):
        self.pipe = Mock()
        self.pipe.stream = io.BytesIO(b"".join(self.record(i) for i in range(1,31)))

    def append(self,*rows):
        self.pipe.stream.seek(0,2)
        self.pipe.stream.writelines(rows)

    @staticmethod
    def wait_row(seq,stamp,age=1000,transport="1,-,direct"):
        raw = bytearray(49)
        raw[0] = 48
        raw[6:12] = bytes.fromhex("000880000880")
        for off in (13,25,37):
            raw[off+5] = 16
        out = raw.hex()
        raw[5] = 4
        return (f"D0,session,{seq},{stamp},{stamp+age},49,ok,follow_wait,0,0,"
                f"{raw.hex()},{out},0,{transport}\n").encode()

    def test_read_only_hint_requires_fresh_unspent_continuous_press(self):
        reader = Relay(self.pipe,clock=lambda:450000)
        with patch("relay.os.write") as write:
            self.assertEqual(reader.hold_hint(),"WAIT")
            self.append(self.wait_row(31,465000))
            reader.clock = lambda:467000
            self.assertEqual(reader.hold_hint(),"WAIT")
            self.append(*(self.wait_row(i,i*15000) for i in range(32,35)))
            reader.clock = lambda:515999
            self.assertEqual(reader.hold_hint(),"WAIT")
            reader.clock = lambda:516000
            self.assertEqual(reader.hold_hint(),"READY")
            self.assertEqual(reader.hold_hint(),"READY")
            self.assertEqual((reader.index,reader.seq,reader.expiry,reader.used),(0,0,0,0))
            reader.clock = lambda:561001
            self.assertIsNone(reader.hold_hint())
            self.assertFalse(reader.sent)
            write.assert_not_called()

    def test_read_only_hint_cannot_recover_through_a_report_gap(self):
        reader = Relay(self.pipe,clock=lambda:450000)
        self.append(self.wait_row(31,465000),self.wait_row(32,515001),
                    self.wait_row(33,530000))
        reader.clock = lambda:535000
        self.assertEqual(reader.hold_hint(),"RELEASE")
        self.assertEqual(reader.accept(b"F2 1 1 570000 534000 0\n")[2],"stop")
        self.assertFalse(reader.sent)

    def test_slow_wait_never_preserves_a_click_across_the_stall(self):
        reader = Relay(self.pipe,clock=lambda:450000)
        self.append(self.wait_row(31,465000),self.wait_row(32,480000,10001),
                    self.wait_row(33,495000,21636),self.wait_row(34,518000))
        reader.clock = lambda:520000
        with patch("relay.os.write") as write:
            reply = reader.accept(b"F2 1 1 550000 519000 0\n")
            self.assertEqual((reply[2],reply[4]),("stop","WAIT LAG"))
            self.assertEqual((reader.press,reader.used),(465000,0))
            write.assert_not_called()

    def test_interruption_while_waiting_for_fresh_report_invalidates_edge(self):
        for row in (self.record(33,"release"),
                    self.wait_row(33,495000,1000,"2,IO::EAGAINWaitWritable,recovered"),
                    self.wait_row(33,530001)):
            self.pipe.stream = io.BytesIO(b"".join(self.record(i) for i in range(1,31)))
            reader = Relay(self.pipe,clock=lambda:450000)
            self.append(self.wait_row(31,465000),self.wait_row(32,480000,10001),
                        row,self.wait_row(34,545000))
            reader.scan()
            self.assertNotEqual(reader.press,465000)
            self.assertEqual(reader.wait_edge,0 if b"release" not in row else 545000)
            self.assertFalse(reader.sent)

    def test_consumed_press_cannot_requalify_on_a_good_wait(self):
        reader = Relay(self.pipe,clock=lambda:450000)
        self.append(self.wait_row(31,465000))
        reader.clock = lambda:467000
        with patch("relay.os.write",side_effect=lambda fd,msg:len(msg)) as write:
            self.assertEqual(reader.accept(b"F2 1 1 515000 466500 0\n")[2],"wait")
            self.append(self.wait_row(32,480000,10001),self.wait_row(33,495000),
                        self.wait_row(34,510000),self.wait_row(35,525000))
            reader.clock = lambda:528000
            self.assertEqual(reader.accept(b"F2 2 1 570000 512000 0\n")[2],"stop")
            self.assertEqual(reader.press,0)
            self.assertEqual(write.call_count,1)

    def test_catch_up_after_slow_initial_snapshot(self):
        snapshot = relay.pi._snapshot
        def while_scanning(stream,offset,budget):
            yield from snapshot(stream,offset,budget)
            if offset==0:
                self.append(*(self.record(i) for i in range(31,37)))
        with patch.object(relay.pi,"_snapshot",while_scanning),patch("relay.os.write") as write:
            reader = Relay(self.pipe,clock=lambda:36*15000+4000)
            self.assertEqual((reader.count,reader.idle,reader.last),(36,36,36*15000))
            self.assertFalse(reader.sent)
            write.assert_not_called()

    def test_partial_line_and_release_require_25_new_reports(self):
        self.append(self.record(31,"held",True),self.record(32)[:20])
        def finish(_):
            self.append(self.record(32)[20:],*(self.record(i) for i in range(33,57)))
        with patch("relay.time.sleep",side_effect=finish) as sleep:
            reader = Relay(self.pipe,clock=lambda:56*15000)
            self.assertEqual(reader.idle,25)
            sleep.assert_called_once()

    def test_stopped_source_and_held_button_are_distinct(self):
        with patch("relay.time.monotonic",side_effect=[0.,2.1]):
            with self.assertRaisesRegex(ValueError,r"50ms.*50\.001ms"):
                Relay(self.pipe,clock=lambda:30*15000+50001)
        self.append(self.record(31,"held",True))
        with patch("relay.time.monotonic",side_effect=[0.,2.1]):
            with self.assertRaisesRegex(ValueError,"連続待機.*0/25.*held"):
                Relay(self.pipe,clock=lambda:31*15000)

    def test_selection_wait_consumes_logs_but_never_grants(self):
        incoming = Mock(buffer=io.BytesIO(b"ATTACH\nCLOCK\n"))
        replies = io.StringIO()
        with (patch.object(relay.sys,"stdin",incoming),patch.object(relay.sys,"stdout",replies),
              patch.object(relay.pi,"open_current"),patch.object(relay,"FollowPipe"),
              patch.object(relay,"Relay") as reader,patch("relay.os.write") as write,
              patch.object(relay.select,"select",side_effect=[([],[],[]),([1],[],[]),([1],[],[])])):
            relay.serve()
            reader.return_value.scan.assert_called_once_with()
            reader.return_value.accept.assert_not_called()
            write.assert_not_called()
            self.assertEqual(len(replies.getvalue().splitlines()),3)

    def test_no_skips_or_future_timestamps(self):
        self.assertEqual(Relay(self.pipe,clock=lambda:30*15000+50000).idle,30)
        with self.assertRaisesRegex(ValueError,"現在時刻より先"):
            Relay(self.pipe,clock=lambda:30*15000-1)
        self.append(self.record(32))
        with self.assertRaises(ValueError):
            Relay(self.pipe,clock=lambda:32*15000)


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
                wire.idle()
                self.assertTrue(select.select([wire.link.process.stdout],[],[],1)[0])
                wire.poll()
                self.assertEqual(wire.hold_hint(),"WAIT")
                self.assertIsNone(wire.pending)
                self.assertFalse(select.select([fd],[],[],0)[0])
                press = time.monotonic_ns()//1000
                raw = bytearray.fromhex(packet)
                raw[6:12] = bytes.fromhex("000880000880")
                for off in (13,25,37):
                    raw[off+5] = 16
                out = raw.hex()
                raw[5] = 4
                with log.open("a") as stream:
                    stream.write(f"D0,session,31,{press},{press},49,ok,follow_wait,0,0,{raw.hex()},{out},0,1,-,direct\n")
                time.sleep(.006)
                start = time.monotonic()
                self.assertEqual(wire.grant(1,start,40,clicked_at=start),"wait")
                self.assertTrue(select.select([wire.link.process.stdout],[],[],1)[0])
                wire.poll()
                self.assertIsNone(wire.pending)
                line = os.read(fd,512)
                self.assertRegex(line,rb"^F2 1 1 \d+ \d+ 0\n$")
                self.assertEqual(int(line.split()[4]),press)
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
        for received,gz in [(1.064999,40),(1.12,0),(1.09,21),(1.09,-39),(1.09,41),
                            (1.09,-61),(1.09,59),(1.09,True),(1.09,False),(1.09,40.0),(1.09,"40")]:
            self.assertEqual(self.wire.grant(1,received,gz,clicked_at=1.01),"stop")
        write.assert_not_called()

    @patch("link.time.monotonic_ns",return_value=1100000000)
    @patch("link.time.monotonic",return_value=1.1)
    def test_waits_for_complete_ack_and_zero_start_and_never_queues(self,*args):
        w = self.wire
        packets = []
        def collect(fd,data):
            packets.append(data)
            return len(data)
        with patch("link.os.write",side_effect=collect):
            w.grant(1,1.07,-40,clicked_at=1.02)
            w.grant(1,1.08,20,clicked_at=1.02)
            self.assertEqual(len(packets),1)
            w.link.process.stdout.read.side_effect = [b'[1,1,"wa', b'it",1098000000]\n',
                                                      b'[1,2,"hold",1099000000]\n',b'[1,3,"stop",1099999999]\n']
            w.poll()
            self.assertIsNotNone(w.pending)
            self.assertEqual(w.grant(1,1.08,40,clicked_at=1.02),"wait")
            self.assertEqual(w.grant(1,1.09,-60,clicked_at=1.02),"hold")
            self.assertEqual(w.grant(1,1.10,20,clicked_at=1.02),"stop")
        self.assertEqual([int(p.split()[5]) for p in packets],[0,0,-60])
        self.assertEqual({int(p.split()[4]) for p in packets},{link._click_bound(w.probe,1.02)})
        self.assertLess(int(packets[0].split()[4]),1020000)

    @patch("link.time.monotonic",return_value=1.1)
    @patch("link.os.write")
    def test_bad_cutoff_or_changed_click_cannot_send(self,write,clock):
        w = self.wire
        for ts in (.999,1.09,float("nan")):
            self.assertEqual(w.grant(1,1.08,0,clicked_at=ts),"stop")
        write.assert_not_called()
        write.side_effect = lambda fd,data: len(data)
        self.assertEqual(w.grant(1,1.08,0,clicked_at=1.02),"wait")
        self.assertEqual(w.grant(1,1.08,0,clicked_at=1.03),"stop")
        write.assert_called_once()

    @patch("link.time.monotonic_ns",return_value=1100000000)
    @patch("link.time.monotonic",return_value=1.1)
    def test_stop_explanation_cannot_authorize_a_command(self,*args):
        w = self.wire
        w.pending = (1,1,1.09)
        w.index = w.seq = 1
        for reply in (b'[1,1,"wait",1098000000,"WAIT LAG"]\n',
                      b'[1,1,"stop",1098000000,"unexpected"]\n'):
            w.link.process.stdout.read.return_value = reply
            with self.assertRaises(ValueError):
                w.poll()
        w.link.process.stdout.read.return_value = b'[1,1,"stop",1098000000,"WAIT LAG"]\n'
        w.poll()
        self.assertEqual((w.phase,w.stop_reason),("stop","WAIT LAG"))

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

    @patch("link.time.monotonic",return_value=1.1)
    def test_hint_never_renews_expires_and_is_rate_limited(self,clock):
        w = self.wire
        writes = []
        with patch("link.os.write",side_effect=lambda fd,msg:writes.append(msg) or len(msg)):
            self.assertIsNone(w.hold_hint())
            w.idle()
            w.idle()
            self.assertEqual(writes,[b"HINT 1\n"])
            w.link.process.stdout.read.side_effect = [b'["HINT",1,',b'"READY"]\n',
                                                       b'["HINT",2,"RELEASE"]\n']
            w.poll()
            self.assertIsNone(w.hold_hint())
            clock.return_value = 1.133
            w.poll()
            self.assertEqual(w.hold_hint(),"READY")
            w.idle()
            self.assertEqual(len(writes),1)
            clock.return_value = 1.251
            self.assertIsNone(w.hold_hint())
            w.idle()
            w.poll()
            self.assertEqual(w.hold_hint(),"RELEASE")
            self.assertEqual(writes,[b"HINT 1\n",b"HINT 2\n"])
            self.assertEqual((w.phase,w.index,w.seq,w.clicked_at),("wait",0,0,None))
            self.assertIs(w.bound,w.probe)

    @patch("link.time.monotonic",return_value=1.1)
    def test_click_during_hint_rechecks_new_frame_and_never_queues(self,clock):
        w = self.wire
        writes = []
        with patch("link.os.write",side_effect=lambda fd,msg:writes.append(msg) or len(msg)):
            w.idle()
            self.assertEqual(w.grant(1,1.09,60,clicked_at=1.03),"wait")
            self.assertEqual(writes,[b"HINT 1\n"])
            w.link.process.stdout.read.return_value = b'["HINT",1,"READY"]\n'
            clock.return_value = 1.13
            self.assertEqual(w.grant(1,1.09,60,clicked_at=1.03),"stop")
            self.assertEqual(w.grant(1,1.12,60,clicked_at=1.04),"stop")
            self.assertEqual(writes,[b"HINT 1\n"])
            self.assertEqual(w.grant(1,1.12,60,clicked_at=1.03),"wait")
            w.idle()
            self.assertEqual(len(writes),2)
            self.assertRegex(writes[1],rb"^F2 1 1 \d+ \d+ 0\n$")
            self.assertIsNone(w.hold_hint())

    @patch("link.time.monotonic",return_value=1.1)
    def test_late_hint_cannot_relax_the_real_permit_timeout(self,clock):
        w = self.wire
        w.pending = (0,1,.990)
        w.link.process.stdout.read.return_value = b'["HINT",1,"READY"]\n'
        w.poll()
        self.assertEqual(w.hold_hint(),"SYNC")
        self.assertIsNone(w.pending)
        for reply in (None,b'[1,2,"hold",1098000000]\n'):
            w.pending = (1,2,.990)
            w.link.process.stdout.read.return_value = reply
            with self.assertRaises(TimeoutError):
                w.poll()
        self.assertEqual(w.phase,"wait")

    @patch("link.time.monotonic",return_value=1.1)
    def test_startup_hint_stall_drains_then_needs_a_new_frame_and_click(self,clock):
        w = self.wire
        writes = []
        output = w.link.process.stdout
        with patch("link.os.write",side_effect=lambda fd,msg:writes.append(msg) or len(msg)):
            w.idle()
            w.hint = (1.08,"READY")
            clock.return_value = 1.201
            w.poll()
            self.assertEqual(w.hold_hint(),"SYNC")
            self.assertIsNone(w.hint)
            self.assertEqual(w.grant(1,1.19,60,clicked_at=1.12),"stop")
            self.assertEqual(w.stop_reason,"PI WAIT")
            for _ in range(20):
                w.idle()
                w.poll()
            self.assertEqual(writes,[b"HINT 1\n"])
            self.assertEqual((w.index,w.seq,w.clicked_at),(0,0,None))
            self.assertIs(w.bound,w.probe)
            output.read.side_effect = [b'["HINT",',None,b'1,"READY"]\n']
            for _ in range(3):
                w.poll()
                self.assertEqual(w.hold_hint(),"SYNC")
            self.assertIsNone(w.pending)
            w.idle()
            output.read.side_effect = [b'["HINT",2,null]\n']
            w.poll()
            self.assertEqual(w.hold_hint(),"SYNC")
            clock.return_value = 1.32
            w.idle()
            output.read.side_effect = [b'["HINT",3,"READY"]\n']
            w.poll()
            self.assertEqual(w.hold_hint(),"READY")
            for old in (1.10,1.23,1.32):
                self.assertEqual(w.grant(2,1.32,60,clicked_at=old),"stop")
            self.assertEqual(writes,[b"HINT 1\n",b"HINT 2\n",b"HINT 3\n"])
            clock.return_value = 1.38
            self.assertEqual(w.grant(3,1.34,60,clicked_at=1.33),"stop")
            self.assertEqual(w.grant(4,1.37,60,clicked_at=1.36),"wait")
            self.assertEqual(len(writes),4)
            self.assertRegex(writes[-1],rb"^F2 4 1 \d+ \d+ 0\n$")

    @patch("link.time.monotonic",return_value=1.1)
    def test_overdue_hint_still_checks_eof_errors_and_identity(self,clock):
        w = self.wire
        for reply,exc in ((b"",RuntimeError),(b'["HINT",2,"READY"]\n',ValueError),
                          (b'{"error":"stopped"}\n',ValueError),
                          (b'[1,1,"hold",1098000000]\n',ValueError)):
            w.pending = (0,1,.98)
            w.link.process.stdout.read.return_value = reply
            with self.assertRaises(exc):
                w.poll()
            self.assertTrue(w.hint_blocked)
        w.link.process.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            w.poll()

    @patch("link.time.monotonic",return_value=1.1)
    def test_selection_and_display_replies_cannot_be_interchanged(self,*args):
        w = self.wire
        for reply in (b'[1,1,"hold",1098000000]\n',b'["HINT",1,"hold"]\n',
                      b'["HINT",2,"READY"]\n',b'["HINT",true,"READY"]\n'):
            w.pending = (0,1,1.09)
            w.link.process.stdout.read.return_value = reply
            with self.assertRaises(ValueError):
                w.poll()
        self.assertIsNone(w.hold_hint())
        w.pending = (1,1,1.09)
        w.link.process.stdout.read.return_value = b'["HINT",1,"READY"]\n'
        with self.assertRaises(ValueError):
            w.poll()
        self.assertEqual(w.phase,"wait")

    def test_relay_rejects_noncanonical_strengths_before_any_io(self):
        for bad in ("21","-39","41","-61","59","-0","+40","040","40.0","40 ","-40 0","40\n"):
            with self.subTest(gz=bad),self.assertRaises(ValueError):
                Relay.accept(None,f"F2 1 2 550000 490000 {bad}\n".encode("ascii"))

    def test_relay_rejects_invalid_lines_before_any_io(self):
        for line in (b"F1 1 1 120 21\n",b"F1 1 1 123 -20 20\n",b"F1 0 1 10 0\n",
                     b"F1 1 1 1 0\nF1 1 2 20 -20\n",b"P1 1 1 0 0 0\n"):
            with self.assertRaises(ValueError):
                Relay.accept(None,line)


if __name__=="__main__":
    unittest.main()
