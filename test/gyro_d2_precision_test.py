"""No capture or SSH. Exercise both policy versions through the same loop."""
import io
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from gyro_d2_point_test import Rig
import point
from point_link import _valid
from point_control import Shot
from point_model import plan, predict


def run_sim(target, end, profile="precision"):
    rig = Rig(target, end=end)
    rig.shot = Shot(target, profile=profile)
    rig.log.update(profile=profile, command=list(rig.shot.command))
    original = rig.status

    def simulated():
        row = original()
        if rig.shot.command[0] == 12 and row["state"] != "idle":
            elapsed = rig.time-rig.first
            if elapsed < .16:
                row.update(state="active", x=min(12,int(elapsed*75)+1), stop=None)
            else:
                row["stop"] = rig.first+.16
        return row

    rig.status = simulated
    result = rig.run()
    if result != point.replay(rig.log):
        raise AssertionError("replay disagreement")
    return rig


class TestPrecision(unittest.TestCase):
    def test_entire_envelope(self):
        for x in [0,*range(-60,-5),*range(6,61)]:
            for y in [0,*range(-38,-7),*range(8,34)]:
                if not x and not y:
                    continue
                standard = plan(x,y)
                test = plan(x,y,"precision")
                self.assertTrue(_valid(1,*test,0))
                self.assertEqual(test[2:], standard[2:])
                self.assertEqual(standard != test, 30 <= abs(x) <= 45)
                self.assertLessEqual(abs(predict(*test)[0]-x), .188)
        self.assertEqual(plan(-44,20,"precision"),(12,117,6,96))
        self.assertEqual(plan(30,0,"precision"),(12,-80,0,0))
        self.assertEqual(plan(45,0,"precision"),(12,-120,0,0))
        for mode in ("fast",False,None):
            with self.assertRaises(ValueError):
                Shot((44,20),profile=mode)

    def test_do_not_move_a_steady_hit(self):
        for x in (-44, 44):
            end = (x+4,-20)
            self.assertEqual(run_sim((x,-20),end,"standard").trim,60)
            rig = run_sim((x,-20),end)
            self.assertEqual(rig.trim,0)
            self.assertTrue(rig.log["score"]["hit"])
            with self.assertRaises(ValueError):
                point.replay(dict(rig.log,profile="standard"))

    def test_one_trim_only_and_original_limits(self):
        for error,expected in [(8,60),(-8,-60),(13,0),(3,0)]:
            rig = run_sim((44,-20),(44+error,-20))
            self.assertEqual([v for _,v in rig.calls if v], [expected] if expected else [])
            self.assertTrue(all(t >= rig.first+.36 for t,v in rig.calls if v))
        self.assertEqual(run_sim((44,-20),(48,-24)).trim,60)
        self.assertEqual(run_sim((44,-20),(48,-30)).trim,0)

    def test_profile_routing(self):
        with patch.object(point,"live") as live, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            point.main(["--offset","-44","20","--profile","precision"])
            live.assert_not_called()
            with self.assertRaises(SystemExit):
                point.main(["--replay",".","--profile","precision"])
            point.main(["--live","--ssh","test@pi","--pick","--repeat","--profile","precision"])
            live.assert_called_once_with("test@pi",None,True,repeat=True,profile="precision")


if __name__ == "__main__":
    unittest.main()
