"""Regression checks on the optional local practice recording. No hardware."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import live


@unittest.skipUnless(live.REFERENCE.is_file(),"Local yellow practice recording required")
class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.practice = live.Practice(live.REFERENCE)
        cls.point = (1043,478)

    def replay(self,change=None,delay=0):
        sim = live.Simulation()
        with (ThreadPoolExecutor(4) as matches, ThreadPoolExecutor(3) as workers,
              closing(live.recording(live.REFERENCE,20700,20700,20734,345687,346254)) as frames):
            trial = live.Trial(self.practice,sim,matches,clock=lambda:frame.received+.010)
            if delay:
                cache = trial.preview.prefetch = live.Prefetch(workers,matches)
            centers = []
            for i,(pts,image) in enumerate(frames):
                if change and i==4:
                    image = image.copy()
                    y,x,paint = change
                    area = image[slice(*y),slice(*x)]
                    area[:] = area[:,:,::-1].copy() if paint is None else paint
                frame = live.Frame(i,pts,image,pts+.005)
                click = live.Click(0,self.point,True) if i==delay else None
                view = trial.step(frame,click)
                if i<delay:
                    cache.ready(frame,self.point)
                    self.assertTrue(cache.entries[0].job.result(timeout=5))
                if view.status=="STOP":
                    break
                centers.append(view.center)
            trial.reset()
        return centers,view.status,sim.decisions

    def test_same_full_height_with_and_without_hover(self):
        centers,state,commands = self.replay()
        self.assertEqual((len(centers),state,set(commands)),(35,"HELD",{0,-60}))
        later,status,gz = self.replay(delay=2)
        self.assertEqual((later[2:],status,set(gz)),(centers[2:],state,{0,-60}))

    def test_off_center_hover_has_same_path_and_first_correction(self):
        baseline,_,commands = self.replay(delay=2)
        self.point = (1067,478)
        shifted,status,gz = self.replay(delay=2)
        self.assertEqual((shifted,gz,status),(baseline,commands,"HELD"))
        self.point = (1110,478)
        self.assertEqual(self.replay(),([],"STOP",[]))

    def test_second_measurement_rejects_occlusion_or_changed_target(self):
        yellow = (15,195,195)
        for name,change in {
            "occluded": ((490,521),(1027,1102),0),
            "neighbor": ((385,575),(955,995),yellow),
            "missing stripe": ((491,513),(1025,1105),yellow),
            "feet": ((547,583),(1025,1105),0),
            "crown": ((382,427),(1025,1105),0),
            "missing body": ((365,597),(1005,1135),0),
            "swapped color": ((365,597),(1005,1135),None),
        }.items():
            with self.subTest(name=name):
                centers,state,commands = self.replay(change)
                self.assertEqual((len(centers),state,commands),(4,"STOP",[]))


if __name__=="__main__":
    unittest.main()
