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
    plan = GyroD0.options(["--follow-yellow"])
    follow = GyroD5::Follow.open(path + ".follow")
    log = File.open(path, "ab")
    GyroD0.build = -> { GyroD0::Bridge.new(plan, point: follow, clock: -> { @now }, log: log) }
    Worker.prepend(GyroD0::Hook)
    @worker = Worker.new(procon: @devices, gadget: @devices)
    PBM::ButtonsSettingConfiguration::Loader.load(setting_path: "examples/gyro_d0/manual.yml")
    STDOUT.sync = true
    STDIN.each_line do |line|
      @now, down = line.split.map(&:to_i)
      out = send_one(raw(down == 1 ? [:right] : []), 0)
      raise "synthesized button" unless out.byteslice(3, 3) == [0, 128, 0].pack("C3")
      puts out.byteslice(23, 2).unpack1("s<") - 12
    end
  end
end

FakeFollowWorker.new.run(ARGV.fetch(0))
"""


@unittest.skipUnless(shutil.which("ruby") and os.getuid(), "requires Ruby and an ordinary user")
class FollowRoundTrip(unittest.TestCase):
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

    def step(self, down, expected=0, at=None):
        self.now = self.now+15_000 if at is None else at
        print(self.now, int(down), file=self.worker.stdin, flush=True)
        self.assertEqual(self.worker.stdout.readline().strip(), str(expected))

    def send(self, selection, state, gz=0, ttl=45_000):
        self.seq += 1
        wire = f"F1 {selection} {self.seq} {self.now+ttl} {gz}\n".encode("ascii")
        self.assertEqual(self.relay.accept(wire)[:3], [selection, self.seq, state])

    def hold(self, selection):
        self.seq = 0
        self.send(selection, "wait")
        self.step(False)
        self.send(selection, "press")
        self.step(True)
        self.send(selection, "hold")
        self.step(True)

    def test_two_selections_require_two_presses(self):
        for selection in (1, 2):
            self.hold(selection)
            for gz in (-20, 0, 20):
                self.send(selection, "hold", gz)
                self.step(True, gz)
            self.step(False)
            self.send(selection, "stop")
            for _ in range(4):
                self.step(False)

    def test_independent_video_and_controller_clocks(self):
        # A 60 Hz camera and a 15 ms controller report do not stay in phase.
        # Model 14 ms spent on tracking, clock uncertainty and SSH delivery.
        frame, report = self.now+1_000, self.now+15_000
        held = False
        gz = 0
        for _ in range(60):
            while report <= frame:
                self.step(held, gz, at=report)
                report += 15_000
            self.now = frame
            phase = "hold" if held else ("wait" if not self.seq else "press")
            gz = -20 if self.relay.state == "hold" else 0
            self.send(1, phase, gz, ttl=36_000)
            held = phase != "wait"
            frame += 16_667
        self.assertEqual(gz, -20)
        self.step(False, at=report)
        self.send(1, "stop")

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
        self.send(2, "hold", 20)
        self.step(True, 20)
        self.pipe.close()
        self.step(True)
        self.step(True)


if __name__ == "__main__":
    unittest.main()
