"""Round-trip a real local FIFO and Ruby PBM worker with simulated USB devices."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"examples"/part) for part in ("gyro_d1", "gyro_d5")]
from relay import FollowPipe, Relay

WORKER = """
require "./test/gyro_d0_test"
require "./examples/gyro_d5/follow"

class FakeFollowWorker < D0Test
  def run(path)
    @id = 0
    @devices = Devices.new
    input, output = IO.pipe
    @devices.define_singleton_method(:to_io) { input }
    @devices.define_singleton_method(:read_nonblock) do |size|
      raise IO::EAGAINWaitReadable if self.input == :wait
      super(size)
    end
    advance = -> { @now += @write_delay }
    @devices.define_singleton_method(:write_nonblock) do |packet|
      super(packet).tap { advance.call }
    end
    plan = GyroD0.options(["--follow-yellow"])
    follow = GyroD5::Follow.open(path + ".follow")
    log = File.open(path, "ab")
    GyroD0.build = -> { GyroD0::Bridge.new(plan, point: follow, clock: -> { @now }, log: log) }
    Worker.prepend(GyroD0::Hook)
    @worker = Worker.new(procon: @devices, gadget: @devices)
    PBM::ButtonsSettingConfiguration::Loader.load(setting_path: "examples/gyro_d0/manual.yml")
    STDOUT.sync = true
    STDIN.each_line do |line|
      @now, down, @write_delay = line.split.map(&:to_i)
      if down == -1
        @devices.input = :wait
        before = @devices.writes.size
        begin
          @worker.procon.read_nonblock(64)
          raise "expected the input wrapper to propagate EAGAIN"
        rescue IO::EAGAINWaitReadable
          raise "extra USB write while waiting" unless @devices.writes.size == before
          puts "wait"
          next
        end
      end
      out = send_one(raw(down == 1 ? [:right] : []), 0)
      raise "synthesized button" unless out.byteslice(3, 3) == [0, 128, 0].pack("C3")
      puts out.byteslice(23, 2).unpack1("s<") - 12
    end
  end
end

FakeFollowWorker.new.run(ARGV.fetch(0))
"""


@unittest.skipUnless(shutil.which("ruby") and os.getuid(), "requires Ruby and an ordinary user")
class FollowFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)/"pbm-gyro-logs"
        root.mkdir()
        log = root/"d0-1234test"
        log.touch(mode=0o600)
        os.mkfifo(str(log)+".follow", 0o600)
        self.worker = subprocess.Popen(["ruby", "-e", WORKER, str(log)], cwd=ROOT,
                                       env=dict(os.environ, SUDO_UID=str(os.getuid())),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.finish)
        self.now = 50_000_000
        for _ in range(30):
            self.step(False)
        stream = log.open("rb")
        self.addCleanup(stream.close)
        self.pipe = FollowPipe(stream, root)
        self.addCleanup(self.pipe.close)
        self.relay = Relay(self.pipe, clock=lambda: self.now)
        self.seq = 0

    def finish(self):
        self.worker.stdin.close()
        self.worker.stdout.close()
        self.assertEqual(self.worker.wait(timeout=5), 0)

    def step(self, down, expected=0, at=None, *, write_delay=0):
        self.now = self.now+15_000 if at is None else at
        print(self.now, int(down), write_delay, file=self.worker.stdin, flush=True)
        self.assertEqual(self.worker.stdout.readline().strip(), str(expected))
        self.now += write_delay

    def input_wait(self, at):
        self.step(-1, "wait", at=at)


class FollowRoundTrip(FollowFixture):
    def send(self, selection, state, gz=0, ttl=45_000):
        self.seq += 1
        wire = f"F2 {selection} {self.seq} {self.now+ttl} {self.click} {gz}\n".encode("ascii")
        self.assertEqual(self.relay.accept(wire)[:3], [selection, self.seq, state])

    def hold(self, selection):
        self.seq = 0
        self.step(True)
        self.click = self.now+5_000
        self.step(True)
        self.send(selection, "wait")
        self.step(True)
        self.send(selection, "hold")
        self.step(True)

    def test_two_selections_require_two_presses(self):
        for selection in (1, 2):
            self.hold(selection)
            for gz in (-60, -40, -20, 0, 20, 40, 60):
                self.send(selection, "hold", gz)
                self.step(True, gz)
            self.step(False)
            self.send(selection, "stop")
            for _ in range(4):
                self.step(False)

    def test_hints_follow_the_physical_latch_and_never_extend_a_lease(self):
        self.assertEqual(self.relay.hold_hint(), "WAIT")
        for _ in range(6):
            self.step(True)
        self.assertEqual(self.relay.hold_hint(), "READY")
        self.assertFalse(self.relay.sent)
        self.click = self.now
        self.send(1, "wait")
        self.step(True)
        self.assertEqual(self.relay.hold_hint(), "RELEASE")
        self.send(1, "hold", 60)
        expiry, sent = self.relay.expiry, dict(self.relay.sent)
        for expected in (60, 60, 0, 0):
            self.step(True, expected)
            self.assertEqual(self.relay.hold_hint(), "RELEASE")
        self.assertEqual((self.relay.expiry, self.relay.sent), (expiry, sent))
        self.step(False)
        self.assertEqual(self.relay.hold_hint(), "WAIT")
        for _ in range(6):
            self.step(True)
        self.assertEqual(self.relay.hold_hint(), "READY")
        self.step(False)
        self.seq, self.click = 0, self.now-1000
        self.send(2, "stop")  # a fresh-looking Mac hint cannot replace a held button
        self.assertEqual(self.relay.sent, sent)

    def test_wait_is_zero_even_when_held_longer_than_the_follow_limit(self):
        self.step(True)
        first = self.now
        for _ in range(210):
            self.step(True)
            self.relay.scan()
        self.assertEqual(self.relay.press, first)
        self.assertFalse(self.relay.sent)
        self.click = self.now
        self.send(1, "wait")
        self.step(True)
        self.send(1, "hold")
        self.step(True)
        self.send(1, "hold", 20)
        self.step(True, 20)
        self.step(False)
        self.send(1, "stop")

    def test_click_must_follow_down_and_survive_until_first_permit(self):
        self.click = self.now
        self.send(1, "stop")  # no button
        self.step(True)
        self.send(1, "stop")  # late press does not revive this selection
        self.click = self.now+500
        self.step(False)
        self.step(True)
        self.step(True)
        self.step(True)
        self.seq = 0
        self.send(2, "stop")  # right down again, but a different press
        self.assertFalse(self.relay.sent)
        for _ in range(4):
            self.step(False)
        self.hold(3)
        self.send(3, "hold", -20)
        self.step(True, -20)

    def test_click_timing_and_frozen_selection(self):
        self.step(True)
        first = self.now
        for _ in range(120):
            self.step(True)
        for sel,stamp in enumerate((first, first-1, first+1, self.now+200_000), 1):
            self.seq, self.click = 0, stamp
            self.send(sel, "stop")  # simultaneous, late press, stale, future
            for _ in range(4):
                self.step(True)
        self.assertFalse(self.relay.sent)
        self.seq, self.click = 0, self.now
        self.send(5, "wait")
        self.step(True)
        self.click += 1
        self.send(5, "stop", 20)  # cannot move the click on renewal
        self.step(True)

    def test_new_selection_cannot_take_over_an_active_press(self):
        self.hold(1)
        self.step(True)
        self.click, self.seq = self.now, 0
        self.send(2, "stop")
        for _ in range(5):
            self.step(True)
        self.click, self.seq = self.now, 0
        self.send(3, "stop")
        self.assertTrue(all(key[0]==1 for key in self.relay.sent))

    def test_first_usb_zero_must_reach_log_before_correction(self):
        self.step(True)
        self.click = self.now+1000
        self.step(True)
        self.send(1, "wait")
        self.now += 500
        self.send(1, "stop", 60)  # USB has not yet seen even the zero
        self.step(True)
        self.send(1, "stop", 20)
        self.step(True)

    def test_release_while_first_zero_and_renewal_are_in_flight(self):
        self.step(True)
        self.click = self.now+500
        self.step(True)
        self.send(1, "wait")
        self.step(False)
        self.send(1, "stop")
        for _ in range(4):
            self.step(False)
        self.hold(2)
        self.send(2, "hold", 20)
        self.step(False)
        self.step(True)
        self.send(2, "stop", 20)
        self.step(True)

    def test_gap_during_wait_consumes_the_old_press(self):
        self.step(True)
        self.click = self.now+500
        self.step(True, at=self.now+50_001)
        self.step(True)
        self.send(1, "stop")
        self.assertFalse(self.relay.sent)

    def test_delayed_wait_needs_a_new_click_after_fresh_usb_completion(self):
        self.step(True)
        press = self.now
        self.step(True, write_delay=19_942)
        delayed = self.now
        self.step(True, write_delay=10_000)
        fresh = self.now
        # Even if all reports are scanned together, a click before or during
        # the stall, or through the end of the next direct write, is stale.
        for index, click in enumerate((press+500, delayed-1, fresh-1, fresh), 1):
            self.seq, self.click = 0, click
            self.send(index, "stop")
            for _ in range(4):
                self.step(True)
        self.assertFalse(self.relay.sent)
        self.seq, self.click = 0, fresh+1
        self.send(5, "wait")
        self.assertEqual(self.relay.used, press)
        self.step(True)
        self.send(5, "hold")
        self.step(True)
        self.send(5, "hold", -20)
        self.step(True, -20)
        self.step(False)
        self.send(5, "stop")

    def test_slow_wait_alone_cannot_authorize_a_click(self):
        self.step(True)
        self.step(True, write_delay=21_636)
        self.now += 1_000
        self.click = self.now
        self.send(1, "stop")
        self.step(True)
        self.send(1, "stop")
        self.assertFalse(self.relay.sent)

    def test_old_wire_and_invalid_initial_values_are_rejected(self):
        self.step(True)
        for line in (b"F1 1 1 50498000 0\n", b"F2 1 1 50498000 0 0\n",
                     b"F2 1 1 50498000 50465000 20\n", b"F2 1 1 50498000 50465000 -21\n",
                     b"F2 1 1 50498000 50465000 40\n", b"F2 1 1 50498000 50465000 -40\n",
                     b"F2 1 1 50498000 50465000 60\n", b"F2 1 1 50498000 50465000 -60\n"):
            with self.assertRaises(ValueError):
                self.relay.accept(line)
        self.assertFalse(self.relay.sent)

    def test_independent_video_and_controller_clocks(self):
        # A 60 Hz camera and a 15 ms controller report do not stay in phase.
        # Model 14 ms spent on tracking, clock uncertainty and SSH delivery.
        self.step(True)
        self.click = self.now+500
        frame, report = self.now+1_000, self.now+15_000
        gz = 0
        for _ in range(60):
            while report <= frame:
                self.step(True, gz, at=report)
                report += 15_000
            self.now = frame
            phase = "hold" if self.seq else "wait"
            gz = -20 if self.relay.state == "hold" else 0
            self.send(1, phase, gz, ttl=36_000)
            frame += 16_667
        self.assertEqual(gz, -20)
        self.step(False, at=report)
        self.send(1, "stop")

    def pending_second_zero(self):
        # Measured USB timings relative to start. Assume the next camera
        # renewal reaches the FIFO at +16.667 ms, before expiry at +24.112.
        self.step(True)
        self.click = self.now+500
        self.step(True)
        start = self.now+1_000
        self.send(1, "wait", ttl=25_112)
        self.step(True, at=start)
        self.step(True, at=start+8_067)
        self.now = start+16_667
        self.send(1, "hold", ttl=24_112)
        return start

    def test_renew_during_input_wait_across_measured_usb_gap(self):
        start = self.pending_second_zero()
        self.input_wait(start+18_000)
        self.step(True, at=start+24_279)  # 167 us past the first expiry
        frame = 33_334
        for report in (40_559, 48_016, 63_699, 79_375, 88_943,
                       104_684, 120_362, 136_273, 143_662):
            if frame < report:
                self.now = start+frame
                self.send(1, "hold", -20, ttl=24_112)
                self.input_wait(self.now+1_000)
                frame += 16_667
            self.step(True, -20, at=start+report)
        self.step(False, at=start+151_000)
        self.send(1, "stop")

    def test_input_wait_at_expiry_cannot_revive_buffered_renewal(self):
        start = self.pending_second_zero()
        self.input_wait(start+24_112)
        self.step(True, at=start+24_279)
        self.send(1, "stop")
        self.step(True, at=start+40_559)

    def test_stronger_renewal_cannot_extend_the_permit_past_50ms(self):
        self.hold(1)
        self.send(1, "hold", 40, ttl=50_000)
        self.step(True, 40)
        sent = dict(self.relay.sent)
        with self.assertRaises(ValueError):
            self.send(1, "hold", -40, ttl=50_001)
        self.assertEqual(self.relay.sent, sent)
        self.step(True, 40)
        self.step(True, 40)
        self.step(True)  # no renewal at the rejected strength

    def test_silence_and_disconnect_both_cancel(self):
        self.hold(1)
        self.send(1, "hold", -20)
        self.step(True, -20)
        self.step(True, -20)
        self.step(True)  # deadline reached while still held
        self.send(1, "stop")
        for _ in range(4):
            self.step(False)
        self.hold(2)
        self.send(2, "hold", 40)
        self.step(True, 40)
        self.pipe.close()
        self.step(True)
        self.step(True)


if __name__ == "__main__":
    unittest.main()
