"""Reported development denominators and exact controls. No on-disk flights required."""
from csv import DictReader
from pathlib import Path
from unittest import TestCase

from scripts.flexed_v8_same_material import authorized_call
from scripts.flexed_v8_completion_delta import COHORTS,contrast
from scripts.flexed_v8_return_reserve import rows


def csv_rows(name):
    with Path("docs/FLEXED_V8_"+name+".csv").open() as f:
        return list(DictReader(f))


class ReportedEvidence(TestCase):
    def test_text_only_reflection_cannot_become_a_reading(self):
        cfg=dict(instruction="inspect every authorized point",model="fixed",effort="medium")
        data=dict(task=cfg["instruction"],scene={},plan_xml="",evaluation={})
        q=dict(input=data,model="fixed",reasoning_effort="medium",image_sha256=[])
        self.assertTrue(authorized_call(cfg,"srdrone",q))
        for name in ("typefly","original","flexed"):
            self.assertFalse(authorized_call(cfg,name,q))
        for bad in (dict(task="a different inspection"),dict(question_photos=[]),
                    dict(authorized_task="another task"),dict(analysis="missing constraint")):
            self.assertFalse(authorized_call(cfg,"srdrone",dict(q,input=dict(data,**bad))))
        self.assertFalse(authorized_call(cfg,"srdrone",dict(q,image_sha256=["x"])))
        self.assertFalse(authorized_call(cfg,"srdrone",dict(q,reasoning_effort="other")))

    def test_loss_identity_only_on_paired_deliveries(self):
        obs=csv_rows("COMPLETION_DELTAS")
        cohort=tuple(r for r in COHORTS if max(r[1])<=61)
        audited=list(contrast(cohort))
        self.assertEqual(len(obs),60)
        self.assertEqual(obs,[{k:str(v) for k,v in r.items()} for r in audited])
        for r in obs:
            if r["paired"]=="False":
                self.assertEqual(r["overlap"],"")
                self.assertEqual(r["call_count"],"")
                self.assertIn(720.,(float(r["reference_restricted"]),float(r["flexed_restricted"])))

    def test_only_joint_check_can_be_used(self):
        ref=csv_rows("RETURN_RESERVE")
        self.assertEqual(len(ref),312)
        self.assertEqual(ref,[{k:str(v) for k,v in row.items()} for row in rows()])
        self.assertEqual(sum(r["discrepancy"]=="True" for r in ref),84)
        self.assertEqual(sum(r["infeasible_even_without_repair"]=="True" for r in ref),20)
        self.assertEqual(sum(r["discrepancy"]=="True" and int(r["balance"])==13 for r in ref),6)
        self.assertFalse(any(r["discrepancy"]=="True" and int(r["group"])==61 for r in ref))

    def test_no_material_no_effect_size(self):
        obs=csv_rows("OBSERVED_ALTERNATIVES")
        self.assertEqual(len(obs),49)
        good=[r for r in obs if r["status"]=="conditional"]
        self.assertEqual(len(good),30)
        self.assertEqual(sum(float(r["delta_vs_issued_s"])<0 for r in good),5)
        self.assertTrue(all(bool(r["delta_vs_issued_s"])==(r in good) for r in obs))

    def test_receipt_deliveries_and_real_windows(self):
        jobs=csv_rows("RECEIPT_CLOCKS")
        actions=csv_rows("RECEIPT_CHOICES")
        self.assertEqual(len(jobs),16)
        self.assertEqual(sum(int(r["attempts"]) for r in jobs),78)
        self.assertEqual(sum(int(r["connecting_timeouts"]) for r in jobs),3)
        self.assertTrue(all(int(r["pre_write"])==int(r["no_write"])==0 for r in jobs))
        self.assertEqual(sum(r["dispatched"]=="True" for r in actions),6)
        self.assertEqual(sum(r["strict_use"]=="True" for r in actions),2)
        for r in actions:
            if r["dispatched"]=="True":
                self.assertGreater(float(r["lead_at_departure_s"]),0.)
                self.assertGreaterEqual(float(r["movement_after_write_s"]),0.)
                self.assertIn(r["decision"],r["joint_feasible"].split())
