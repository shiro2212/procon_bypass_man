"""Synthetic timestamps, positions and simulated outputs. No image data or model."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import balloon_retention as bench

POINT = [1000,520]
CASE = dict(id="case",recording="capture",point=POINT,dx10=20,distance="far",motion="fast",
            pts=[1+i*.0165 for i in range(12)])
FRAMES = [bench.live.Frame(i,t,None,t+.0097) for i,t in enumerate(CASE["pts"])]


class Fake:
    rejection = ""
    proposal = (1000.,520.,60.,85.,.8)
    used_yolo = True

    def __init__(self,practice,pool,detector,*,clock):
        self.link = bench.live.Simulation()
        self.detector = detector
        self.events = []

    def step(self,frame,click):
        if click or frame.index==8:
            self.detector(None,POINT)
        if frame.index==8:
            self.events.append({"recheck":frame.index})
        if frame.index>=8:
            self.link.grant(1,frame.received,-20,clicked_at=FRAMES[0].received)
        return bench.live.View(frame,"HELD" if frame.index>=8 else "CHECK",
                               center=(1000+2*frame.index,520),height=85,flow=(1.,0.))

    def stop(self,frame,reason):
        return bench.live.View(frame,"STOP",reason=reason)

    def reset(self):
        self.events.clear()


def row(mode="fixed",frames=FRAMES,version="hybrid",factory=Fake):
    return bench.replay(factory,None,None,lambda *_:[],frames,"case",POINT,0,mode,version)


class Scoring(unittest.TestCase):
    def test_prior_signature_ignores_host_load_but_not_output(self):
        old = row()
        self.assertEqual(old["proposal"],list(Fake.proposal))
        new = deepcopy(old)
        new["trace"][1]["ms"] += 1.5
        new["inference_ms"][0] += 2.
        self.assertEqual(bench.signature(old),bench.signature(new))
        new["trace"][3]["xy"][0] += 1
        self.assertNotEqual(bench.signature(old),bench.signature(new))
        new = deepcopy(old)
        new["decisions"][0] = 20
        self.assertNotEqual(bench.signature(old),bench.signature(new))

    def test_position_clock_and_commands(self):
        r = row()
        s = bench.score(r,CASE)
        self.assertEqual(s["duration_ms"],181.5)
        self.assertEqual(s["first_command_ms"],165.)
        self.assertEqual(s["commands"],2)
        self.assertEqual((s["good10"],s["correct_start"],s["full"]),(1,1,1))
        self.assertEqual((s["click_calls"],s["track_calls"]),(1,1))
        self.assertEqual(r["events"],[dict(recheck=8)])
        self.assertEqual(r["trace"][8]["flow"],[1.,0.])
        self.assertEqual(r["trace"][8]["height"],85.)
        r["trace"][10]["xy"][0] += 11
        self.assertEqual(bench.score(r,CASE)["good10"],0)
        r["negative"] = 1
        s = bench.score(r,CASE)
        self.assertEqual((s["wrong"],s["start"],s["correct_start"]),(1,1,0))

    def test_zeros_stop_and_paired_subset(self):
        a,b = row(frames=FRAMES[:10]),row(version="lock")
        a["trace"][-1].update(xy=None,state="STOP",reason="LOST")
        a["trace"][-1]["decision"] = None
        a["decisions"].pop()
        self.assertEqual(bench.score(a,CASE)["duration_ms"],132.)
        table = bench.summarize_pair([a,b],{"case":CASE})
        self.assertEqual(table["start_change"],dict(gained=["case"],lost=[]))
        self.assertEqual(table["hybrid"]["common_track"]["n"],8)
        self.assertEqual(table["lock"]["common_duration_ms"]["n"],1)
        self.assertEqual(table["hybrid"]["start"],0)
        b = row(frames=FRAMES[:1],version="lock")
        self.assertEqual(bench.score(b,CASE)["duration_ms"],0.)
        b["trace"][0].update(xy=None,state="STOP",reason="REJECTED")
        table = bench.summarize_pair([a,b],{"case":CASE})
        self.assertEqual(table["lock"]["duration_ms"]["mean"],0.)
        self.assertEqual(table["lock"]["common_duration_ms"]["n"],0)
        self.assertEqual(table["lock"]["yolo_duration_ms"]["n"],1)
        self.assertEqual(table["lock"]["yolo_duration_ms"]["mean"],0.)
        with self.assertRaises(ValueError):
            bench.summarize_pair([a,a],{"case":CASE})

    def test_late_check_not_counted_and_late_grant_is_fatal(self):
        class Late(Fake):
            def step(self,frame,click):
                self.link.grant(1,frame.received,20,clicked_at=frame.received)
                return super().step(frame,click)
        with patch.object(bench,"sleep"),patch.object(bench,"perf_counter",side_effect=[0.]*5+[.036]):
            r = row(mode="paced",frames=FRAMES[:1])
            self.assertEqual(r["trace"][0]["reason"],"STALE")
            self.assertEqual(bench.score(r,CASE)["accepted"],0)
        with patch.object(bench,"sleep"),patch.object(bench,"perf_counter",side_effect=[0.]*5+[.036]):
            with self.assertRaisesRegex(ValueError,"Late grant"):
                row(mode="paced",frames=FRAMES[:1],factory=Late)
