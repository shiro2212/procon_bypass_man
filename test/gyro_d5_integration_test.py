"""Mac wire through Pi relay, local FIFO and simulated PBM USB reports. No SSH."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gyro_d5_fifo_test as fifo

sys.path.insert(0, str(fifo.ROOT/"examples"/"gyro_d2"))
import link
import relay


class HeldClickIntegration(fifo.FollowFixture):
    # The two monotonic clocks have a 17 second offset and a 2 ms probe RTT.
    def setUp(self):
        super().setUp()
        self.mac = link.FollowLink("test@offline")
        self.mac.link.process = Mock()
        self.mac.link.process.poll.return_value = None
        pi, host = self.now*1000, self.host_ns()
        self.mac.bound = self.mac.probe = (host-2_000_000, pi-1_000_000, pi-1_000_000, host)

    def host_ns(self):
        return (self.now+17_000_000)*1000

    def send_frame(self, click, expected, age=.010, *, gz=-20):
        # Only transport and clocks are faked. Both ends encode and validate
        # their own timestamps, sequence numbers, state and command.
        with (patch.object(link, "os") as transport, patch.object(link, "time") as host,
              patch.object(relay, "time") as pi):
            host.monotonic.return_value = now = self.host_ns()/1e9
            host.monotonic_ns.return_value = self.host_ns()
            pi.monotonic_ns.return_value = self.now*1000
            transport.write.side_effect = lambda fd, data: len(data)
            phase = self.mac.grant(1, now-age, gz, clicked_at=click)
            if phase == "stop":
                transport.write.assert_not_called()
            else:
                reply = self.relay.accept(transport.write.call_args.args[1])
                self.mac.link.process.stdout.read.return_value = json.dumps(reply).encode()+b"\n"
                self.mac.poll()
                phase = self.mac.phase
            self.assertEqual(phase, expected)

    def start(self):
        for _ in range(210):  # Waiting for a click must not use up the 3 s limit.
            self.step(True)
        click = self.host_ns()/1e9
        for _ in range(6):  # Collect motion evidence.
            self.step(True)
        self.send_frame(click, "wait")
        self.step(True)
        self.started = self.now
        self.send_frame(click, "hold")
        self.step(True)  # Acknowledges the zero start.
        self.send_frame(click, "hold")
        self.step(True, -20)
        return click

    def test_changing_strengths_never_restarts_the_three_second_limit(self):
        click = self.start()
        strengths = (60, 40, 20, 0, -20, -40, -60)
        for i in range(197):
            gz = strengths[i % len(strengths)]
            self.send_frame(click, "hold", gz=gz)
            self.step(True, gz)
        self.assertEqual(self.now-self.started, 2_985_000)
        self.send_frame(click, "hold", gz=60)
        self.step(True)  # stop at exactly 3 s despite a fresh permit
        self.send_frame(click, "stop", gz=60)
        self.step(True)

    def test_preheld_click_and_release_before_client_notices(self):
        click = self.start()
        self.send_frame(click, "hold", gz=60)
        self.step(False)  # A queued nonzero renewal cannot overtake release.
        self.step(True)
        self.send_frame(click, "stop")
        self.step(True)

    def test_nearly_stale_frame_keeps_only_the_remaining_lease(self):
        click = self.start()
        self.step(True, -20)
        sent = self.now
        self.send_frame(click, "hold", age=.034999, gz=-60)
        # The 50 ms lease is tied to the frame, not the later send.
        self.step(True, -60, at=sent+8_000)
        self.step(True, at=sent+16_000)

    def test_stale_mac_frame_cannot_renew_the_previous_command(self):
        click = self.start()
        self.send_frame(click, "hold", gz=60)
        self.step(True, 60)
        self.send_frame(click, "stop", age=.035001, gz=-60)
        # The last fresh lease lasts at most 40 ms from its send time.
        self.step(True, 60)
        self.step(True)
        self.step(True)

    def test_release_and_repress_while_tracking_invalidates_click(self):
        self.step(True)
        self.step(True)
        click = self.host_ns()/1e9
        self.step(False)
        for _ in range(6):
            self.step(True)
        self.send_frame(click, "stop")
        self.step(True)


if __name__ == "__main__":
    unittest.main()
