"""No recordings, model, camera or controller; the scorer uses synthetic timestamps."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import balloon_speed as speed
from gyro_d5_balloon_retention_test import CASE, row


def example(v="lock",round_no=0,n=0):
    r = row(version=v)
    r.update(negative=n,round=round_no)
    if round_no:
        r["mode"]="paced"
        for t in r["trace"]:
            t["age_ms"]=3.
    return r


class Paired(unittest.TestCase):
    def test_parity_checks_every_value_excluding_wall_time(self):
        source=example()
        del source["round"]
        got=example("fast")
        got["trace"][0]["ms"]+=99
        got["trace"][0]["inference_ms"][0]+=6
        speed.validate_trial(got,source,CASE)
        for key in ("state","reason","xy","pts","height","flow","prediction","velocity","caution","decision"):
            different=deepcopy(got)
            different["trace"][-1][key]="changed"
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,"Fixed replay changed"):
                speed.validate_trial(different,source,CASE)
        for key in ("point","proposal","used","rejection","decisions","events"):
            different=deepcopy(got)
            different[key]="changed"
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,"Fixed replay changed"):
                speed.validate_trial(different,source,CASE)

    def test_real_clock_requires_unchanged_measurements_and_full_span_or_stop(self):
        r=example("fast",1)
        speed.validate_trial(r,example(),CASE)
        r["trace"][3]["xy"][0]+=1
        with self.assertRaisesRegex(ValueError,"Nonterminal mismatch"):
            speed.validate_trial(r,example(),CASE)
        r=example("fast",1)
        r["trace"][-1]["age_ms"]=35
        speed.validate_trial(r,example(),CASE)
        r["trace"][-1]["age_ms"]=35.01
        with self.assertRaisesRegex(ValueError,"Late decision"):
            speed.validate_trial(r,example(),CASE)
        r["trace"].pop()
        with self.assertRaisesRegex(ValueError,"prefix exhausted"):
            speed.validate_trial(r,example(),CASE)
        r["trace"][-1].update(state="STOP",reason="STALE",xy=None,decision=None)
        speed.validate_trial(r,example(),CASE)

    def test_trial_order_crossover_and_persistent_worker_fence(self):
        for i in range(4):
            for n in range(3):
                self.assertEqual(speed.order(i,n,1),speed.order(i,n,2)[::-1])
        with ThreadPoolExecutor(4) as pool:
            speed.drain(pool,4)
            tickets=[pool.submit(abs,-j) for j in range(16)]
            speed.drain(pool,4)
            self.assertTrue(all(f.done() for f in tickets))

    def test_distinguish_late_rejections_and_stale_stops(self):
        a,b=example("lock",1),example("fast",1)
        for r in (a,b):
            r["trace"]=r["trace"][:1]
            r["trace"][0].update(state="STOP",xy=None)
            r["inference_ms"]=r["trace"][0]["inference_ms"]
            r["decisions"]=[]
        a["trace"][0].update(reason="REJECTED",age_ms=36.)
        b["trace"][0].update(reason="STALE",age_ms=34.)
        stats=speed.summarize_pair([a,b],{"case":CASE},{("case",0):example()})
        self.assertEqual((stats["lock"]["late"],stats["lock"]["stale"]),(1,0))
        self.assertEqual((stats["fast"]["late"],stats["fast"]["stale"]),(0,1))
        self.assertEqual(stats["fast"]["yolo_duration_ms"]["n"],1)
        self.assertEqual(stats["fast"]["yolo_duration_ms"]["mean"],0.)

    def test_rounds_keep_paired_denominators(self):
        reference={("case",n):example(n=n) for n in range(3)}
        rows=[example(v,r,n) for v in speed.VERSIONS for r in range(3) for n in range(3)]
        stats=speed.summarize(rows,[CASE],reference)
        self.assertEqual(stats["fixed"]["lock"]["n"],1)
        self.assertEqual(stats["paced"]["fast"]["n"],2)
        self.assertEqual(stats["paced_background"]["fast"]["n"],4)
        self.assertEqual(stats["paced"]["fast"]["common_track"]["n"],22)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            speed.summarize(rows[:-1]+[rows[0]],[CASE],reference)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"round-01"
            speed.save_round(folder,[r for r in rows if r["round"]==1],[CASE],reference)
            self.assertEqual(len((folder/"pairs.jsonl").read_text().splitlines()),6)
            self.assertEqual(len((folder/"byclip.csv").read_text().splitlines()),7)
            self.assertEqual(json.loads((folder/"summary.json").read_text())["paced"]["fast"]["start"],1)


if __name__=="__main__":
    unittest.main()
