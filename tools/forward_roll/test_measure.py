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


class WaitTraceTests(unittest.TestCase):
    patterns = {"line": {"jump": 2, "hold": 2, "angles": [0.] * 5}}
    wait_angles = {"line": 8.}
    waiting = [(0, 0, "start"), (20000, 0, "play"), (35000, 0, "wait"), (54000, 0, "wait")]
    tail = [(65000, 1, "play"), (81000, 1, "play"), (97000, 1, "play"),
            (99000, 0, "play"), (115000, 0, "done")]

    def trace(self, rows):
        last = 0
        trace = "ROLL_REASON,0,line,test\n"
        for t, b, event in rows:
            if t == 65000:
                trace += "ROLL_WAIT,65000,line,release,31666\n"
            i = -1 if event in ("done", "abort") else t*60//1000000
            trace += rec(t, t-last, i, b, event).replace("probe9", "line")
            last = t
        return io.StringIO(trace)

    def trial(self, rows):
        log = m.analyze(self.trace(rows), True, self.patterns, self.wait_angles)
        self.assertEqual(log["discontinuities"], 0)
        return log["trials"][0]

    def test_released_mid_slot(self):
        # First B shares a slot with wait. At 97 ms, elapsed index 5 still
        # represents tail offset 1, so B is on until the next report.
        a = self.trial(self.waiting + self.tail)
        self.assertEqual(a["issues"], [])
        self.assertEqual(a["reports"]["indices"], [0, 1, 2, 3, 3, 4, 5, 5])
        self.assertEqual(a["reports"]["skipped"], [])
        self.assertEqual((a["first_b_us"], a["b_us"]), (65000, 34000))
        self.assertAlmostEqual(a["phase60"]["first_b_frame"]["4"], .1)
        self.assertAlmostEqual(a["phase60"]["first_b_frame"]["5"], .9)
        log = m.analyze(self.trace(self.waiting + self.tail))
        self.assertEqual(log["ignored"], 2)
        self.assertEqual(log["events"]["wait"], 2)
        self.assertEqual(log["trials"][0]["issues"], [])

    def test_limit_and_report_slip(self):
        waiting = self.waiting + [(t, 0, "wait") for t in range(70000, 200000, 15000)]
        for t in (200000, 208000, 218000, 233334):
            a = self.trial(waiting + [(t, 1, "play"), (t+18000, 1, "play"),
                                      (t+34000, 0, "play"), (t+50000, 0, "done")])
            if t < 233334:
                self.assertEqual(a["issues"], [])
                self.assertEqual(a["b_us"], 34000)
            else:
                self.assertIn("invalid_wait", a["issues"])
        a = self.trial(waiting + [(200000, 0, "wait"), (201000, 0, "abort")])
        self.assertIn("invalid_wait", a["issues"])

    def test_interrupted_wait(self):
        for end in ([], [(63000, 1, "abort")]):
            a = self.trial(self.waiting + end)
            self.assertEqual(a["issues"], [])
            self.assertIsNone(a["first_b_us"])
            self.assertIsNone(a["phase60"])
        a = self.trial(self.waiting + [(65000, 0, "done")])
        self.assertIn("missing_b_after_wait", a["issues"])

    def test_bad_wait_or_tail(self):
        for rows, issue in [
            (self.waiting[:1] + [(20000, 0, "wait")], "invalid_wait"),
            (self.waiting + [(65000, 0, "play")], "invalid_wait"),
            (self.waiting + self.tail[:1] + [(66000, 0, "wait")], "invalid_wait"),
            (self.waiting + self.tail[:1] + [(66000, 0, "play")], "pattern_file_mismatch"),
            (self.waiting + [(104001, 1, "play")], "playback_gap"),
            (self.waiting + self.tail[:-1] + [(114999, 0, "done")], "short_pattern"),
            (self.waiting + [(65000, 1, "wait")], "malformed"),
        ]:
            a = self.trial(rows)
            self.assertIn(issue, a["issues"])
            self.assertIsNone(a["phase60"])
        log = m.analyze(self.trace(self.waiting + self.tail), False, self.patterns, {})
        self.assertIn("wait_not_configured", log["trials"][0]["issues"])
        self.assertEqual(m.analyze(self.trace(self.waiting[2:]))["orphan_rows"], 2)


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
