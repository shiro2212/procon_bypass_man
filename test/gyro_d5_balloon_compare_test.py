"""Validate the offline split, scoring and evaluation units, without recordings."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d5"))
import balloon_compare as compare
import balloon_data as data


class Evaluation(unittest.TestCase):
    def test_exclusions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            movies = {f"20231201-{i:06d}":str(root/f"20231201-{i:06d}.mp4") for i in range(34)}
            for p in movies.values():
                Path(p).write_bytes(b"held")
            (root/"paths.json").write_text(json.dumps(movies))
            plan = json.dumps([dict(recording=list(movies)[i%34]) for i in range(112)]).encode()
            (root/"plan.json").write_bytes(plan)
            training = root/"20260101-123456.mp4"
            training.write_bytes(b"training only")
            rejected = [root/"20230625-123456.mp4",root/"20230702-123456.mp4",root/"20231010-123456.mp4"]
            for p in rejected:
                p.write_bytes(b"frozen")
            alias = root/"20250101-112233.mp4"
            alias.write_bytes(b"held")
            with patch.object(data,"PLAN_SHA",sha256(plan).hexdigest()):
                self.assertEqual(data.check_sources(root,[training]),set(movies))
                for p in [alias,Path(next(iter(movies.values()))),*rejected]:
                    with self.assertRaises(ValueError):
                        data.check_sources(root,[p])
                (root/"plan.json").write_bytes(plan+b" ")
                with self.assertRaises(ValueError):
                    data.check_sources(root,[training])

    def test_match_uses_reference_topleft(self):
        self.assertEqual(compare.iou((30,40,20,40,.5),(20,20,20,40,0)),1)
        self.assertEqual(compare.iou((30,40,20,40,.5),(40,20,20,40,0)),0)

    def test_start_requires_nonzero(self):
        z = dict(id="a",recording="A",point=[900,400],dx10=25,distance="near",motion="fast")
        row = dict(id="a",version="hybrid",mode="fixed",negative=0,decisions=[0,0],
                   inference_ms=[],proposal=None,used=False,
                   trace=[dict(state="CHECK",xy=[900,400],ms=1,reason="") for _ in range(11)])
        s = compare.score(row,z)
        self.assertEqual((s["correct"],s["armed"],s["start"],s["any10"],s["good10"]),(1,1,0,1,0))
        row["trace"][10]["xy"] = [935,400]
        row["decisions"].append(-20)
        self.assertEqual(compare.score(row,z)["good10"],1)
        self.assertEqual(compare.score(row,z)["start"],1)
        row["trace"][0]["xy"] = [911,400]
        self.assertEqual(compare.score(row,z)["wrong"],1)
        row["trace"][0]["xy"] = [900,400]
        row["negative"] = 2
        self.assertEqual(compare.score(row,z)["wrong"],1)
        self.assertEqual(compare.score(row,z)["correct"],0)
