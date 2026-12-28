"""D1 stop timing and displacement. Simulated numbers only."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d1"))
from measure import Frame, ORDER
from stop_motion import measure_stop


START = 48+24


def sample(trial=1, count=5, residual=0., size=5.5):
    frames = []
    sign = 1 if trial % 2 else -1
    for i in range(-48,151):
        t = i/60
        steps = min(count,max(0,i-23))
        settling = min(1,max(0,(i-23-count-12)/30))
        x = 2.5 - sign*(size*steps + residual*settling)
        frames.append(Frame(48.+t, 123.+t+.001*(i%2), x, 1+.25*(i%3), .90, 5, t))
    return frames


class StopTest(unittest.TestCase):
    def test_short_and_long_steps(self):
        for k in ORDER:
            for count in (1,2,3,5,10,11):
                for extra in (-.55,.65):
                    with self.subTest(trial=k,count=count,extra=extra):
                        frames = sample(k,count,extra)
                        result = measure_stop(frames,1920,k)
                        self.assertEqual(result["onset"], frames[START].received)
                        self.assertEqual(result["last"], frames[START+count-1].received)
                        self.assertEqual(result["steps"],count)
                        self.assertAlmostEqual(result["tail"],extra)
                        self.assertAlmostEqual(result["endpoint"],count*5.5+extra)
                        self.assertEqual(result["path"][START],(frames[START].received,5.5))
                        self.assertEqual(result["path"][-1][0],frames[-1].received)
                        self.assertAlmostEqual(result["path"][-1][1],result["endpoint"])

    def test_endpoint_from_1950_ms(self):
        frames = sample()
        for f in frames:
            if 1.70 < f.t < 1.95:
                f.x += .3
            elif 1.95 <= f.t < 2.20:
                f.x -= .4
        frames[-3].quality = .01
        result = measure_stop(frames,1920,1)
        self.assertAlmostEqual(result["endpoint"],27.5)
        self.assertEqual(len(result["path"]),len(frames)-1)
        self.assertNotIn(frames[-3].received,[t for t,x in result["path"]])

    def test_no_movement_or_bad_window(self):
        for frames,w,k in (([],1920,1), (sample(),0,1), (sample(),1920,3),
                           (sample(),1920,True),(sample(2),1920,1),
                           (sample(count=0),1920,1),(sample(size=.1),1920,1),
                           (sample(count=17),1920,1),(sample(count=1,size=50),1920,1),
                           (sample()[30:],1920,1),(sample()[:140],1920,1)):
            with self.assertRaises(ValueError):
                measure_stop(frames,w,k)

    def test_no_skipping_an_uncertain_boundary(self):
        for i in (6,55,START-1,START,START+2,START+4,START+5,START+8):
            for fault in ("lost","low","gap","drop","pts","stall","back",
                          "time","conflict","nan","vertical","spike"):
                with self.subTest(i=i,fault=fault):
                    frames = sample()
                    f = frames[i]
                    if fault=="lost": f.method = "lost"
                    if fault=="low": f.quality = .49
                    if fault=="gap": del frames[i]
                    if fault=="drop": f.dropped += 1
                    if fault=="pts": f.pts += .001
                    if fault=="stall": f.received += .012
                    if fault=="back": f.received = frames[i-1].received
                    if fault=="time": f.t = frames[i-1].t
                    if fault=="conflict": f.reason = "disagreement"
                    if fault=="nan": f.x = float("nan")
                    if fault=="vertical": f.y += 6
                    if fault=="spike": f.x += 6
                    with self.assertRaises(ValueError):
                        measure_stop(frames,1920,1)

    def test_timing_and_ambiguity(self):
        for fault in ("second","return","creep","jump","plateau","bad_tail","noise"):
            frames = sample(count=1)
            if fault=="second":
                for f in frames[START+11:]: f.x -= 5
            if fault=="return":
                for f in frames[START+1:]: f.x += 5.5
            if fault=="creep":
                for j,f in enumerate(frames[START+12:]): f.x += min(.04*j,2.)
            if fault=="jump": frames[START].x -= 4.5
            if fault=="plateau": frames[START+2].quality = 0
            if fault=="bad_tail":
                for f in frames[-12:]: f.quality = 0
            if fault=="noise":
                for f in frames[:42:2]: f.x += 1.8
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                measure_stop(frames,1920,1)


if __name__ == "__main__":
    unittest.main()
