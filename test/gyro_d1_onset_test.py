"""Stationary controls, both signs, frame timing and ambiguous initial motion."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from measure import Frame, ORDER
from onset import detect


ONSET = 48 + 24


def sample(trial=1, gain=1.):
    sign = 1 if trial % 2 else -1
    frames = []
    for i in range(-48, 151):
        t = i / 60
        steps = max(0, min(6, i-23))
        x = 3.5 - sign * 5.2 * steps * gain
        frames.append(Frame(12.+t, 803.+t + .0002*(i % 3), x,
                            -.5 + (i % 2)*.2, .92, 7, t))
    return frames


class OnsetTest(unittest.TestCase):
    def test_first_frame_and_direction(self):
        for k in ORDER:
            with self.subTest(trial=k):
                frames = sample(k)
                result = detect(frames,1920,k)
                f = frames[ONSET]
                self.assertEqual(result["received"], f.received)
                self.assertEqual(result["previous"], frames[ONSET-1].received)
                self.assertEqual(result["pts"], f.pts)
                self.assertAlmostEqual(result["threshold"], 1.2)
                self.assertAlmostEqual(result["delta"], 5.2)
                with self.assertRaises(ValueError):
                    detect(frames,1920,1 if not k%2 else 2)

    def test_noise_and_resolution(self):
        frames = sample()
        self.assertAlmostEqual(detect(frames,960,1)["threshold"], .6)
        for f in frames[:46:2]:
            f.x += .45
        for f in frames[1:46:2]:
            f.x -= .45
        self.assertAlmostEqual(detect(frames,1920,1)["threshold"], 1.8)
        for f in frames[:46:2]:
            f.x += 2
        with self.assertRaises(ValueError):
            detect(frames,1920,1)

    def test_no_motion_or_invalid(self):
        for g,w,k in (([],1920,1), (sample(),0,1), (sample(),1920,3),
                      (sample(),1920,True), (sample(),float("nan"),1),
                      (sample()[30:],1920,1),(sample(gain=0.),1920,1),
                      (sample()[:ONSET+2],1920,1)):
            with self.assertRaises(ValueError):
                detect(g,w,k)

    def test_do_not_skip_bad_first_transition(self):
        for i in (2,43,49,ONSET-1,ONSET,ONSET+1,ONSET+2):
            for fault in ("lost","low","miss","drop","pts","stall","back",
                          "time","queue","conflict","nan","vertical"):
                with self.subTest(i=i,fault=fault):
                    frames = sample()
                    f = frames[i]
                    if fault=="lost": f.method = "lost"
                    if fault=="low": f.quality = .49
                    if fault=="miss": del frames[i]
                    if fault=="drop": f.dropped += 1
                    if fault=="pts": f.pts += .001
                    if fault=="stall": f.received += .030
                    if fault=="back": f.received = frames[i-1].received
                    if fault=="time": f.t = frames[i-1].t
                    if fault=="queue":
                        for j in range(i-2,i+1):
                            frames[j].received += (j-i+3)*.005
                    if fault=="conflict": f.reason = "disagreement"
                    if fault=="nan": f.x = float("nan")
                    if fault=="vertical": f.y += 8
                    with self.assertRaises(ValueError):
                        detect(frames,1920,1)

    def test_ambiguous_burst(self):
        for i in (37,47,48,55):
            frames = sample()
            frames[i].x -= 5
            with self.assertRaises(ValueError):
                detect(frames,1920,1)
        for frame,offset in ((ONSET,200.),(ONSET+1,5.2),(ONSET+2,4.9)):
            frames = sample()
            frames[frame].x = 3.5 - offset
            with self.assertRaises(ValueError):
                detect(frames,1920,1)

    def test_independent_of_tail(self):
        frames = sample()
        expected = detect(frames,1920,1)
        for f in frames[ONSET+3:]:
            f.quality = 0.
            f.dropped += 1
            f.x = 0.
        self.assertEqual(detect(frames,1920,1),expected)


if __name__ == "__main__":
    unittest.main()
