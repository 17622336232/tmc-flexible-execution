"""Contradictions must be resolved *before* a reading can release a question."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from test_flexed_v8_timing_protocol import make


def issue(root,modify,n=51):
    cfg,settings,robot=make(root,n)
    images=[]
    rows=[]
    questions=[]
    for i,site in enumerate(("S1","S2")):
        robot.move(site)
        view,_=robot.observe()
        pic="onboard_%04d"%(i+1)
        reference={k:view[k] for k in ("key","sha256","received","exposure")}
        (root/(pic+".json")).write_text(json.dumps(reference))
        field=robot.inspection.name(site)
        images.append(dict(label=site,data=view["data"]))
        questions.append(dict(view=site,object_id=site,field=field,image_id=pic))
        value=True if field=="cracked" else False if field=="blocked" else 2
        rows.append(dict(object_id=site,facts={field:value},evidence_image_id=pic))
    raw={"records":rows}
    modify(raw)
    prior=deepcopy(raw)
    model=SimpleNamespace(calls=1,request=lambda *a:raw)
    robot.bind(model)
    packet=dict(authorized_task=cfg["instruction"],question_photos=questions,
                current_image_id=questions[1]["image_id"],recent_images=[dict(image_id=questions[0]["image_id"])])
    result=model.request("Read only",packet,images)
    assert raw==prior
    return robot,result


class EvidenceScope(TestCase):
    def exercise(self,modify,n=51):
        with TemporaryDirectory() as tmp:
            return issue(Path(tmp),modify,n)

    def test_bad_row_cannot_authorize_a_new_question(self):
        for k in ("incomplete","missing","未完成","unresolved","pending"):
            for n in (51,52):
                r,out=self.exercise(lambda raw:raw.update({k:["S1"]}),n)
                self.assertFalse(r.packet_ok[1])
                self.assertEqual(set(r.ledger.rows),{"S2"})
                self.assertFalse(r.ledger.permits("D1"))
                self.assertNotIn("S1",r.ledger.released)
                self.assertTrue(r.ledger.permits("D2"))
                self.assertFalse(r.ledger.permits("H"))

    def test_uncertain_text_cannot_be_accepted_as_permission(self):
        for extra in (dict(incomplete=["S3","S4"],note="S1 occluded, answer is only a guess"),
                      dict(note="Cannot verify this exposure"),dict(incomplete="S1"),
                      dict(missing=[{"uncertain":"S1"}]),dict(uncertain=True)):
            r,_=self.exercise(lambda raw:raw.update(extra))
            self.assertFalse(r.packet_ok[1])
            self.assertFalse(r.ledger.rows)
            self.assertFalse(r.ledger.permits("D1"))

    def test_caveat_cannot_hide_in_advice_before_projection(self):
        for command in ("S1 not clear, repeat",{"type":"move","goal":"S2","note":"S1 doubtful"},
                        {"move":"H","reason":"cannot read S1"},{"type":"stop"},
                        {"type":"move","goal":"S1 uncertain"},{"type":"move","goal":"S2","immediate":True}):
            for k in ("action","next_action"):
                r,out=self.exercise(lambda raw:raw.update({k:command}))
                self.assertFalse(r.packet_ok[1])
                self.assertFalse(r.ledger.permits("D1"))
                self.assertFalse(r.ledger.rows)
                self.assertTrue(out.get("unverified_advice"))

    def test_exact_advice_is_inert_and_never_changes_the_flight(self):
        for name in ("action","next_action"):
            r,out=self.exercise(lambda raw:raw.update({name:{"type":"move","goal":"S3"}}))
            self.assertTrue(r.packet_ok[1])
            self.assertTrue(r.ledger.permits("D1"))
            self.assertEqual(r.active(),"S2")
            self.assertEqual(set(out),{"records"})

    def test_limited_local_doubt_never_erases_other_photos(self):
        r,_=self.exercise(lambda raw:raw["records"][0].update(note="guess"))
        self.assertFalse(r.ledger.permits("D1"))
        self.assertTrue(r.ledger.permits("D2"))
        self.assertNotIn("S1",r.ledger.rows)

    def test_disputed_duplicate_cannot_confirm_the_first_claim(self):
        def modify(raw):
            raw["records"].append(dict(raw["records"][0],note="disputed"))
        r,_=self.exercise(modify)
        self.assertFalse(r.ledger.permits("D1"))
        self.assertTrue(r.ledger.permits("D2"))

    def test_disjoint_reminder_keeps_valid_readings_and_activated_jobs(self):
        for k in ("incomplete","missing","未完成","unresolved","pending"):
            for n in (51,55,59):
                with self.subTest(name=k,mission=n):
                    r,out=self.exercise(lambda raw:raw.update({k:["S4","S3"]}),n)
                    self.assertTrue(r.packet_ok[1])
                    self.assertEqual(set(out),{"records"})
                    self.assertEqual({q.name for q in r.ledger.outstanding},{"D1","D2","S3","S4"})
                    self.assertFalse(r.ledger.permits("H"))
                    self.assertTrue(r.ledger.permits("D2"))

    def test_multiple_or_ambiguous_lists_are_not_projected(self):
        for wrong in ({"未完成":["S3","S4"],"pending":["S3","S4"]},
                      {"pending":["S3","S4"],"missing":["S1"]},
                      {"未完成":["S3","S4"],"note":"S1 is uncertain"},
                      {"pending":["S3","S4","S3"]}):
            r,out=self.exercise(lambda raw:raw.update(wrong))
            self.assertFalse(r.packet_ok[1])
            self.assertFalse(r.ledger.permits("H"))
            if "note" in wrong or "missing" in wrong:
                self.assertFalse(r.ledger.permits("D1"))
