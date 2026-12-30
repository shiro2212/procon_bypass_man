"""Causal v42 tracking and paired review, using only synthetic frames."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch as mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "gyro_d4"))
from enemy_aim_changes import switches
from enemy_aim_track import patch
from enemy_lock_track import LocalTarget
from enemy_recovery_audit import continuity, differences, gallery, reviewed_stats, verdicts
from enemy_recovery_track import Memory, Recovery, ink, locate, veto
from enemy_track import Detection


def det(x=960):
    return Detection((x-20,500,x+20,580),.6)


def marker(i, identity, verdict):
    return dict(window="C1", frame=i, id=identity, box=det().box if identity else None,
                audit={}, dt=.016, review=dict(classification=verdict, note="note & evidence"))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(42).integers(0,256,(540,960),np.uint8)
        self.color = np.full((540,960,3),(90,90,90),np.uint8)
        self.color[250:275,470:490] = (0,255,255)
        self.color[14:55,285:430] = (255,0,0)
        self.color[14:55,525:675] = (0,255,255)
        self.frame = self.gray, self.color
        self.d = det()

    def test_ink_uses_both_team_tones(self):
        features = ink(self.color,self.d,(120,30))
        self.assertAlmostEqual(features[1],.625)
        self.assertIsNone(veto(features))
        self.assertIsNotNone(veto(ink(self.color,self.d,(30,120))))

    def test_unknown_hud_does_not_suppress_or_recover(self):
        image = np.zeros_like(self.color)
        t = Recovery()
        self.assertEqual(t.update((self.gray,image),0,[self.d])[0],1)
        self.assertFalse(Memory.valid_color(image,self.d,None))

    def test_reasons_and_uncertainty(self):
        for f,reason in [((0,.02,.02,1),"no_ink"), ((.60,.28,.20,1),"ally"),
                         ((0,.4,.01,.5),"off_hue"),((0,.2,.15,.01),"dark")]:
            self.assertEqual(veto(f),reason)
        self.assertIsNone(veto(None))

    def test_invalid_selection_never_bypasses_gate(self):
        t = Recovery()
        self.assertIsNone(t.update(self.frame,0,[det(300)])[0])
        self.assertTrue(t.needs_frame())
        for i in range(1,5):
            self.assertIsNone(t.update(self.frame,i/60,[])[0])
            self.assertTrue(t.audit["blocked"])
        self.assertIsNone(t.memory)

    def test_weak_color_requires_consecutive_frames_after_measurement(self):
        t = Recovery()
        t.update(self.frame,0,[self.d])
        weak = self.gray, np.zeros_like(self.color)
        self.assertEqual(t.update(weak,.02,[])[0],1)
        self.assertEqual(t.update(self.frame,.04,[])[0],1)
        self.assertEqual(t.update(weak,.06,[])[0],1)
        self.assertIsNone(t.update(weak,.08,[])[0])
        self.assertIsNone(t.update(self.frame,.10,[])[0])
        self.assertEqual(t.update(self.frame,.12,[self.d])[0],1)

    def test_return_only_after_confirmation(self):
        t = Recovery()
        t.update(self.frame,0,[self.d])
        blank = np.zeros_like(self.gray), self.color
        self.assertEqual(t.update(blank,.02,[])[2],"lost")
        self.assertIsNone(t.update(self.frame,.04,[])[0])
        self.assertEqual(t.update(self.frame,.06,[])[2],"resume")
        self.assertTrue(t.audit["resumed"])
        self.assertIsNone(t.item.score)
        self.assertIsNone(t.base.item)
        self.assertEqual(t.base.measured,0)
        self.assertEqual(t.update(self.frame,.08,[])[2],"track")
        self.assertFalse(t.audit["resumed"])

    def test_single_return_is_never_rendered(self):
        t = Recovery()
        t.update(self.frame,0,[self.d])
        blank = np.zeros_like(self.gray),self.color
        for idx,frame in enumerate([blank,self.frame,blank,blank,self.frame],1):
            self.assertIsNone(t.update(frame,idx/60,[])[0])

    def test_no_ghost_after_timeout(self):
        t = Recovery()
        t.update(self.frame,0,[self.d])
        t.update((np.zeros_like(self.gray),self.color),.02,[])
        for i in range(2,12):
            t.update(self.frame,i*.02,[])
        self.assertIsNone(t.item)
        self.assertFalse(t.needs_frame())

    def test_gap_forgets_prior(self):
        for stamp in (.4,0,-.01):
            t = Recovery()
            t.update(self.frame,0,[self.d])
            self.assertIsNone(t.update(self.frame,stamp,[])[0])
            self.assertFalse(t.needs_frame())

    def test_new_detection_has_priority(self):
        t = Recovery()
        t.update(self.frame,0,[self.d])
        t.update((np.zeros_like(self.gray),self.color),.02,[])
        t.update(self.frame,.04,[])
        with mock.object(Memory,"recover",side_effect=AssertionError("old memory used")):
            self.assertEqual(t.update(self.frame,.06,[self.d])[:3],(2,self.d,"switch"))

    def test_reject_flat_or_ambiguous_match(self):
        self.assertIsNone(locate(self.gray,np.zeros((20,30),np.uint8),(480,270),20,.4,.03))
        chip = patch(self.gray,self.d)
        current = np.zeros_like(self.gray)
        current[253:287,460:477] = chip
        current[253:287,483:500] = chip
        self.assertIsNone(locate(current,chip,(480.,270.),25,.4,.03))

    def test_no_inferred_motion_on_missing_image(self):
        t = Recovery()
        self.assertEqual(t.update(None,0,[]),(None,None,"idle",None))
        self.assertFalse(t.needs_frame())

    def test_reject_reverse_disagreement(self):
        raw = LocalTarget()
        raw.update(self.gray,0,[self.d])
        m = Memory(self.d,0,raw,self.gray)
        with mock("enemy_recovery_track.locate",side_effect=[((480,270),1),((480,270),1),((490,270),1)]):
            self.assertIsNone(m.find(*self.frame,(120,30),.04,{}))


class ReviewTests(unittest.TestCase):
    def test_matched_reviews_are_exact(self):
        data = [marker(0,1,"enemy"),marker(1,1,"false")]
        verdict = dict(window="C1",frame="0",classification="enemy")
        for invalid in [[verdict],[verdict,verdict],[verdict,dict(verdict,frame=1,classification="bad")]]:
            with self.assertRaises(ValueError):
                verdicts(data,invalid,{"enemy","false"})

    def test_review_categories_do_not_erase_unknowns(self):
        rows = [marker(i,1,v) for i,v in enumerate(("enemy","same","wrong","false","unknown"))]
        summary = reviewed_stats(rows)
        self.assertEqual(summary["enemy_frames"],3)
        self.assertEqual(summary["unknown_frames"],1)
        self.assertAlmostEqual(summary["false_s"],.016)

    def test_diff_windows_and_html_escaping(self):
        a = [marker(i,k,"enemy") for i,k in enumerate([1,1,None,None,None])]
        b = [marker(i,k,"same") for i,k in enumerate([1,None,1,1,2])]
        b[1]["audit"]["blocked"] = "off_hue"
        out = list(differences({41:a,42:b}))
        self.assertEqual([e["frames"] for e in out],[1,2,1])
        with TemporaryDirectory() as d:
            gallery(Path(d),out)
            page = (Path(d)/"differences.html").read_text()
            self.assertIn("note &amp; evidence",page)
            self.assertIn("window=C1&amp;frame=1",page)

    def test_silent_gap_splits_duration_even_with_id_reuse(self):
        original = [marker(i,j,"enemy") for i,j in enumerate((1,None,None,2))]
        candidate = [marker(i,j,"same") for i,j in enumerate((1,None,1,2))]
        results = {(r["mode"],r["subset"]):r for r in continuity({41:original,42:candidate})}
        self.assertEqual(results["v42","all"]["runs"],3)
        self.assertEqual(results["filter_only","enemy"]["runs"],2)
        self.assertIsNone(results["v42","false"]["median_ms"])

    def test_same_id_return_is_not_a_switch(self):
        rows = [dict(marker(i,k,"same"),pts=i/60,event=e) for i,(k,e) in enumerate(
            [(1,"acquire"),(None,"lost"),(1,"resume"),(2,"switch")])]
        events = list(switches(rows,0))
        self.assertEqual([(a["frame"],b["frame"]) for a,b in events],[(2,3)])


if __name__ == "__main__":
    unittest.main()
