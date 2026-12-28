"""Synthetic version-1 records only. Neither a capture device nor a Pi is used."""
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"examples"/"gyro_d2"))
from point_control import Sample, Shot
from point_diagnostics import diagnose, main, read
from point_session import Session, result, review
from point import replay


def fixture(before=23, end=29, n=72, startup=0, write=True, trial=2, profile="standard"):
    target, first = (30, -19), 11.
    shot = Shot(target, trial, profile)
    nx = shot.command[0]
    active_frames, stop = (5, first+.079) if nx == 6 else (10, first+.160)
    rows, trim_time = [], None
    for i in range(-60, n+1):
        received = first + i/60 + .007
        now = received+.004
        state = "idle" if i < 0 else "active" if i < active_frames else "hold" if i < 72 else "release"
        step = max(0, i+1) if i < active_frames else nx
        last = first+(step-1)*.013 if step else None
        seen = last if state == "active" else received-.004
        status = dict(id=trial if step else 0, state=state, startup=startup, x=step, y=min(3,step),
                      trim=shot.trim if trim_time else 0, first=first if step else None,
                      stop=stop if i >= active_frames else None, last=last, seen=seen, age=now-seen,
                      release=seen if state == "release" else None, trim_time=trim_time)
        x = 0 if i < 8 else before if i < 35 else end
        y = 0 if i < 8 else -19
        # Non-zero origin checks signed residuals before and after the trim.
        frame = [received-.009, received, x+1.5, y-.25, .95, 0.]
        label, pulse = shot.update(Sample(*frame), status, now)
        rows.append([frame, status, now, label, pulse])
        if pulse and write:
            trim_time = received+.007
    record = dict(version=1, trial=trial, target=list(target), command=list(shot.command), rows=rows,
                  complete=shot.done, capture=dict(drops_total=3, drops_before_tracking=3, interval_ms=16.667))
    if profile != "standard":
        record["profile"] = profile
    if shot.done:
        record["score"] = shot.score(status)
    else:
        record.update(failure="ValueError", drops_at_stop=3)
    return record


class DiagnosticsTest(unittest.TestCase):
    def test_recorded_profile_controls_replay(self):
        self.assertEqual(diagnose(fixture())["profile"], "standard")
        record = fixture(profile="precision", before=26)
        d = diagnose(record)
        self.assertTrue(d["valid"], d)
        self.assertEqual(d["profile"], "precision")
        self.assertIsNone(d["pre_trim"])
        record["profile"] = "standard"
        self.assertFalse(diagnose(record)["valid"])
        record["profile"] = "unknown"
        self.assertFalse(diagnose(record)["valid"])

    def test_auto_report_separates_diagnostics_from_scores(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            root = Path(tmp)
            session = Session(root)
            for record in (fixture(trial=1,n=56), fixture(trial=2,n=58),
                           fixture(trial=3,startup=1,end=32), fixture(trial=4,end=37)):
                trial = record["trial"]
                session.begin(trial)
                lines = replay(record) if record["complete"] else ["中断"]
                self.assertEqual(session.save(record, lines), result(record))
                folder = root/f"{trial:04d}"
                self.assertEqual(json.loads((folder/"point.json").read_text()), record)
                detail = json.loads((folder/"hold.json").read_text())
                self.assertTrue(detail["diagnostic_only"])
                self.assertEqual(detail["valid"], trial != 1)
                self.assertIn("診断専用", (folder/"summary.txt").read_text())
            self.assertIn("保持中は評価不可", out.getvalue())
            self.assertIn("残差 X+1.00 Y+0.00px", out.getvalue())
            with (root/"trials.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["verdict"] for r in rows], ["ABORT","ABORT","CHECK","OUTSIDE"])
            self.assertEqual(rows[1]["error_px"], "")
            lines = (root/"summary.txt").read_text().splitlines()
            self.assertIn("採点1回　範囲内0回　参考1回　中断2回", lines[0])
            self.assertIn("7.00px", lines[1])
            self.assertIn("3/4回", lines[-3])
            self.assertIn("2.00px", lines[-2])
            self.assertIn("1.00px", lines[-1])
            (root/"0002"/"hold.json").write_text("{}")
            self.assertEqual(review(root, replay), lines)

    def test_hold_before_release_no_change_of_verdict(self):
        for n, startup, verdict in ((58,0,"ABORT"),(72,1,"CHECK"),(72,0,"INSIDE")):
            record = fixture(n=n, startup=startup)
            original = deepcopy(record)
            d = diagnose(record)
            self.assertEqual(original, record)
            self.assertTrue(d["valid"],d)
            self.assertEqual(d["verdict"], verdict)
            self.assertEqual(d["pre_trim"]["dx"],7)
            self.assertEqual((d["hold"]["x"],d["hold"]["y"]), (29,-19))
            self.assertEqual((d["hold"]["dx"],d["hold"]["dy"]), (1,0))
            self.assertEqual((d["hold"]["frames"],d["hold"]["inside"]), (15,15))
            self.assertEqual(d["hold"]["arrival_ms"],590.3)
            self.assertEqual((d["trim_requested"],d["trim_written"]),(-60,-60))

    def test_reverse_sign_and_nonarrival(self):
        d = diagnose(fixture(before=38, end=37))
        self.assertEqual(d["verdict"],"OUTSIDE")
        self.assertEqual(d["trim_written"],60)
        self.assertEqual(d["pre_trim"]["dx"],-8)
        self.assertEqual(d["hold"]["dx"],-7)
        self.assertIsNone(d["hold"]["arrival_ms"])
        self.assertIsNone(diagnose(fixture(before=30))["pre_trim"])

    def test_independent_pre_trim_not_an_endpoint(self):
        for record in (fixture(n=56),fixture(write=False)):
            d = diagnose(record)
            self.assertFalse(d["valid"])
            self.assertIsNone(d["hold"])
            self.assertEqual(d["pre_trim"]["error"],7)
            self.assertTrue(d["reason"])
        self.assertEqual(d["verdict"], "CHECK")
        self.assertEqual(d["trim_written"],0)

    def test_stale_last_hold_not_confirmed(self):
        rec = fixture(n=57)
        s = rec["rows"][-1][1]
        s["seen"] = rec["rows"][-2][1]["seen"]
        s["age"] = rec["rows"][-1][2]-s["seen"]
        d = diagnose(rec)
        self.assertFalse(d["valid"])
        self.assertIn("最終映像",d["reason"])

    def test_abort_must_follow_last_accepted_hold(self):
        rec = fixture(n=58)
        previous = rec["rows"][-1][1]
        rec["pi_abort"] = dict(previous, state="aborted", seen=previous["seen"]+.016,
                               abort_event="point_stop", abort_seq=200)
        d = diagnose(rec)
        self.assertTrue(d["valid"], d)
        self.assertEqual(d["verdict"], "ABORT")
        rec["pi_abort"]["seen"] = previous["seen"]-.016
        self.assertFalse(diagnose(rec)["valid"])

    def test_reject_corrupt_records_including_after_scoring_window(self):
        good = fixture()
        for change in (
            lambda r: r.update(version=True),
            lambda r: r.update(complete=False),
            lambda r: r.update(trial=3),
            lambda r: r.pop("score"),
            lambda r: r["score"].update(x=0),
            lambda r: r["capture"].update(drops_total=4),
            lambda r: r["command"].__setitem__(1,42),
            lambda r: r["rows"].pop(-2),
            lambda r: r["rows"][-2].__setitem__(4,60),
            lambda r: r["rows"][-2].__setitem__(3,"WAIT"),
            lambda r: r["rows"][-2][0].__setitem__(4,float("nan")),
            lambda r: r["rows"][-2][0].__setitem__(4,True),
            lambda r: r["rows"][-2][1].update(id=1),
            lambda r: r["rows"][-2][1].update(last=11.04),
            lambda r: r["rows"][-2][1].update(state="active"),
            lambda r: r["rows"][-2][1].update(x=5),
            lambda r: r["rows"][-2][1].update(trim=0,trim_time=None),
            lambda r: r["rows"][-2][1].update(seen=10.),
            lambda r: r["rows"][-2][1].update(age="0"),
            lambda r: r["rows"][-2][1].update(startup=2),
            lambda r: r["rows"][-2][1].update(first=None),
            lambda r: r["rows"][-2][1].update(trim_time=11.5),
        ):
            record = deepcopy(good)
            change(record)
            d = diagnose(record)
            self.assertFalse(d["valid"], d)
            self.assertIsNone(d["hold"])
            self.assertIsNone(d["pre_trim"])
            self.assertTrue(d["reason"])
        for value in (None, {}, {"version":1}, fixture(n=-1),fixture(n=1)):
            self.assertFalse(diagnose(value)["valid"])

    def test_cli_only_reads_numeric_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"0002"/"point.json"
            path.parent.mkdir()
            raw = json.dumps(fixture(n=58))
            path.write_text(raw)
            (root/"trials.csv").write_text("INSIDE")
            with redirect_stdout(io.StringIO()) as out:
                main([str(root),"--json"])
            item, = json.loads(out.getvalue())
            self.assertEqual(item["verdict"],"ABORT")
            self.assertEqual(item["hold"]["error"],1)
            with redirect_stdout(io.StringIO()) as out:
                main([str(path)])
            self.assertIn("微調整要求前",out.getvalue())
            self.assertEqual(raw,path.read_text())
            self.assertEqual(list(path.parent.iterdir()),[path])
            path.parent.rename(root/"0003")
            self.assertFalse(next(read(root))["valid"])


if __name__ == "__main__":
    unittest.main()
