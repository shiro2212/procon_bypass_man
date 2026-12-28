"""Deterministic, synthetic data only. Run with python3 -m unittest test_measure."""
import csv
import io
import unittest

import measure as m


def rec(t, dt, i, b, event):
    return f"ROLL,{t},{dt},probe9,{i},{b},{event},2.0160,22.500,3000,2200,3000,2200\n"


def sample_trace():
    return ("[ROLL] probe9\n" + rec(0, 0, -1, 0, "idle") + rec(8000, 8000, 0, 0, "start")
            + rec(18000, 10000, 0, 0, "play") + rec(48000, 30000, 2, 1, "play")
            + rec(58000, 10000, 3, 0, "play") + rec(76000, 18000, -1, 0, "done"))


class TraceTests(unittest.TestCase):
    def test_exact_phase_mass(self):
        log = m.analyze(io.StringIO(sample_trace()), True)
        self.assertEqual(log["period_us"]["n"], 5)
        self.assertEqual(log["over_1f"], 2)
        self.assertEqual(log["ignored"], 1)
        a, = log["trials"]
        self.assertEqual(a["reports"], dict(indices=[0, 0, 2, 3], b=[3],
                                           duplicates=1, skipped=[1]))
        self.assertEqual(a["first_b_us"], 40000)
        self.assertEqual(a["b_us"], 10000)
        # A 10 ms B pulse occupies 60% of a uniformly distributed 60 Hz phase.
        self.assertAlmostEqual(a["phase60"]["missed_b"], .4)
        self.assertAlmostEqual(a["phase60"]["first_b_frame"]["3"], .6)
        self.assertAlmostEqual(a["phase60"]["any_skip"], 1)
        self.assertTrue(a["phase60"]["intervals"])

    def test_log_discontinuity(self):
        log = m.analyze(io.StringIO(sample_trace().replace("48000,30000", "48000,8000")))
        self.assertEqual(log["discontinuities"], 1)
        self.assertIsNone(log["trials"][0]["phase60"])
        self.assertIn("clock_or_log_gap", log["trials"][0]["issues"])

    def test_corrupt_and_terminated(self):
        trace = "ROLL,broken\n" + rec(20, 0, 0, 0, "start") + rec(56000, 55980, -1, 1, "abort")
        trace += rec(70000, 14000, 0, 0, "start")
        log = m.analyze(io.StringIO(trace))
        self.assertEqual(log["malformed"], 1)
        self.assertEqual([a["status"] for a in log["trials"]], ["abort", "truncated"])
        self.assertEqual(log["trials"][0]["reports"]["b"], [])
        self.assertTrue(all(a["phase60"] is None for a in log["trials"]))

    def test_no_valid_records(self):
        with self.assertRaises(ValueError):
            m.analyze(io.StringIO("abc\nROLL,a\n"))

    def test_patterns_mismatch(self):
        fake = {"probe9": {"jump": 0, "hold": 1, "angles": [0., 0., 0.]}}
        a, = m.analyze(io.StringIO(sample_trace()), patterns=fake)["trials"]
        self.assertIn("pattern_file_mismatch", a["issues"])
        self.assertIsNone(a["phase60"])


class TrialTests(unittest.TestCase):
    def test_prefill(self):
        log = m.analyze(io.StringIO(sample_trace()))
        row, = csv.DictReader(io.StringIO(m.template([], 10, 1, 1, log)))
        self.assertEqual(row["gp"], "10")
        self.assertEqual(row["heading_deg"], "22.5")
        self.assertEqual(row["outcome"], "")

    def test_randomized_template(self):
        text = m.template(m.PROBES, 0, 20, 123)
        self.assertEqual(m.report(io.StringIO(text))["blank"], 160)
        rows = list(csv.DictReader(io.StringIO(text)))
        for i in range(0, 160, 8):
            self.assertCountEqual([r["pattern"] for r in rows[i:i+8]], m.PROBES)

    def test_report(self):
        csv_text = ("run,pattern,gp,outcome,land_y_du\n1,ref_b,0,roll,-4\n2,ref_b,0,jump,-110\n"
                    "3,ref_b,0,abort,\n4,ref_b,0,roll,4\n5,ref_b,0,miss,\n6,ref_b,3,reject,\n")
        r = m.report(io.StringIO(csv_text))
        a = r["groups"]["0"]["ref_b"]
        self.assertEqual(a["completed"]["rate"], .5)
        self.assertAlmostEqual(a["completed"]["wilson95"][0], .150039, places=5)
        self.assertAlmostEqual(a["all_recorded"]["rate"], .4)
        self.assertEqual(a["rolls"]["abs_land_y_du"]["mean"], 4)
        self.assertIsNone(r["probes_by_gp"]["3"]["ref_b"])

    def test_bad_outcome_and_duplicates(self):
        for row in ("2,ref_b,0,maybe", "1,ref_b,0,roll"):
            with self.assertRaises(ValueError):
                m.report(io.StringIO("run,pattern,gp,outcome\n1,ref_b,0,roll\n"+row))


class FitTests(unittest.TestCase):
    def test_recover_parameters(self):
        from physics import move, polar
        buf = io.StringIO(m.GROUND+"\n")
        buf.seek(0, 2)
        writer = csv.writer(buf)
        for run, (v0, angle) in enumerate(((.4, 110), (2.016, -90), (1.45, 60))):
            v, p = v0, 0j
            commands = [(0, 1)]*6 + [(angle, 1)]*12 + [(0, 0)]*5 + [(35, .5)]*3
            for i, (deg, r) in enumerate(commands, 1):
                v = move(v, polar(deg, r), 2.016, .4, acc=.093, dec=.11, drag=.005)
                p += v
                writer.writerow([run, i, 2.016, v0, deg, r, p.real, p.imag,
                                 "validation" if run == 2 else "train"])
        buf.seek(0)
        params = m.fit(buf)
        for k, value in dict(follow=.4, acc=.093, dec=.11, drag=.005).items():
            self.assertAlmostEqual(params[k], value, places=5)
        self.assertLess(params["rmse_du"], 1e-5)
        self.assertLess(params["validation_rmse_du"], 1e-5)
        self.assertEqual(params["n_frames"], 52)

    def test_unidentified_model(self):
        with self.assertRaises(ValueError):
            m.fit(io.StringIO(m.GROUND+"\na,1,2,1,0,0,.9,0,train\n"))

    def test_missing_frame(self):
        with self.assertRaises(ValueError):
            m.tracks(io.StringIO(m.GROUND+"\nx,2,2,1,0,1,1.1,0,train\n"))


if __name__ == "__main__":
    unittest.main()
