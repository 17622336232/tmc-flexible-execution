"""Independent public checks for clocks, sealed attempts and joint recourse."""
from pathlib import Path
import unittest

from research.flexed_v8.referee import read
from scripts.flexed_v8_mobile_analysis import check_csv,overlap_at
from scripts.flexed_v8_mobile_mechanism import resource_audit
from scripts.flexed_v8_mobile_resume import terminal_timeout


class Timing(unittest.TestCase):
    def test_deadline_never_bypasses_limit(self):
        failure=dict(type="TransportError",code="timeout",status=None)
        r=dict(error=failure,dispatched_monotonic_seconds=5.,return_monotonic_seconds=50.,
               effective_timeout_seconds=45.)
        self.assertTrue(terminal_timeout(dict(error=failure),[{},r],2,45))
        for fault in ("rate_limit_exceeded","invalid_token","subscription_sharing_usage_limit_exceeded","timeout"):
            self.assertFalse(terminal_timeout(dict(error=failure,external=fault),[r],1,45))
            self.assertFalse(terminal_timeout(dict(error=dict(failure,code=fault,status=429)),[r],1,45))
        self.assertFalse(terminal_timeout(dict(error=failure),[r],2,45))
        self.assertFalse(terminal_timeout(dict(error=failure),[r,{}],2,45))
        self.assertFalse(terminal_timeout(dict(error=failure),[r,r],2,45))

    def test_normalization(self):
        jobs=[(0.,6.,"model",1)]
        acts=[(1.,4.,"move","S2"),(4.,5.,"photo","S2"),(6.,10.,"move","S3")]
        self.assertEqual(overlap_at(jobs,acts,"flexed"),4.)
        self.assertEqual(overlap_at(jobs,acts,"flexed",3.),2.)
        self.assertEqual(overlap_at(jobs,acts,"typefly",3.),2.5)
        self.assertEqual(overlap_at(jobs,acts,"flexed",30.),4.)

    def test_multiple_unknowns(self):
        cfg=read("config/flexed_v8_mobile_02.json")
        result=resource_audit(cfg["policy"],None)
        self.assertEqual(result["count"],180)
        self.assertEqual(result["unsafe"]+result["missed"],0)
        self.assertGreater(result["separate_errors"],0)

    def test_disclosed_clocks(self):
        table=Path("docs/FLEXED_V8_ROW_METRICS.csv")
        if table.exists():
            self.assertTrue(check_csv(table))
class LongRow(unittest.TestCase):
    def test_all_joint_assignments_and_clock_edges(self):
        from scripts.flexed_v8_mobile_limits import limits,CFG
        audit=limits(read(CFG)["policy"])
        self.assertEqual(audit["decisions"],612)
        self.assertEqual(audit["lost"]+audit["unsafe"],0)
        # Continuous deadlines are strict, while the request ceiling is inclusive.
        # A transfer may also need a local S->D leg before arrival.
        self.assertEqual(audit["individual_false_positive"],170)

    def test_handoff_has_to_check_a_late_positive(self):
        from research.flexed_v8.inbound import capacity,tail_order
        from research.flexed_v8.mobile import State
        o=tuple("S%d"%i for i in range(1,7))
        opt=read("config/flexed_v8_mobile_04.json")["policy"]
        s=State(o,{},"S1",0.,708.,12,2,210.)
        self.assertFalse(capacity(s,"S2",opt)["ok"])
        self.assertFalse(capacity(s,"D1",opt)["ok"])
        self.assertRaises(ValueError,tail_order,s,{"S1":True},())
        # One negative receipt and one less outstanding shell can free
        # enough time. Unknowns are never counted as negatives.
        n=State(o,{"S1":False},"S2",0.,692.,11,3,210.)
        self.assertTrue(capacity(n,"S3",opt)["ok"])
        b=State(o,{"S1":True},"S2",0.,692.,11,3,210.)
        self.assertFalse(capacity(b,"S3",opt)["ok"])
        self.assertEqual(tail_order(s,{k:True for k in o},()),tuple("D%d"%i for i in range(6,0,-1)))

    def test_post_positive_action_needs_actual_reply(self):
        from research.flexed_v8.mobile import Ledger
        from research.flexed_v8.mobile_execution import unique_closeup
        ledger=Ledger(("S1","S2"),"v")
        before={}
        ledger.offer=("S1","S2")
        reply=dict(action={"type":"record"})
        self.assertIsNone(unique_closeup(ledger,ledger.offer,before,"S1","a",reply))
        ledger.rows={"S1":dict(object_id="S1",facts={"cracked":True},evidence_image_id="a")}
        self.assertIsNone(unique_closeup(ledger,ledger.offer,before,"S1","a",reply))
        ledger.rows["S2"]=dict(object_id="S2",facts={"cracked":False},evidence_image_id="b")
        self.assertEqual(unique_closeup(ledger,ledger.offer,before,"S1","a",reply),"D1")
        self.assertIsNone(unique_closeup(ledger,(),before,"S1","a",reply))
        self.assertIsNone(unique_closeup(ledger,ledger.offer,before,"S1","b",reply))
        self.assertIsNone(unique_closeup(ledger,ledger.offer,before,"S1","a",dict(action=dict(type="observe"))))
class ReviewedResume(unittest.TestCase):
    def test_multiple_deadlines_are_individually_bound(self):
        from scripts.flexed_v8_mobile_resume import admissible,review_key
        seals=[("one","sha1"),("two","sha2")]
        key=review_key("a",seals,"three")
        self.assertTrue(admissible([5,12],key,key))
        self.assertTrue(admissible([5],None,key))
        self.assertFalse(admissible([],None,key))
        self.assertFalse(admissible([5,12],None,key))
        self.assertFalse(admissible([5,6],key,key))
        self.assertFalse(admissible([5,5],key,key))
        self.assertFalse(admissible([6,5],key,key))
        for changed in (review_key("a",seals,"four"),review_key("b",seals,"three"),
                        review_key("a",seals[::-1],"three")):
            self.assertFalse(admissible([5,12],key,changed))
class RepeatedMeasurements(unittest.TestCase):
    def test_each_new_decision_uses_updated_shutter_statistics(self):
        from unittest.mock import patch
        from statistics import median
        from test_flexed_v8_mobile import SOURCE,MAP,SITES,OPT
        from research.flexed_v8.mobile import Costs,State,select
        c=Costs(MAP,SOURCE)
        s=State(SITES,{},"S1",.001,537.,8,2,150.)
        observations=[]
        def capture(v):
            if v is c.shots:
                observations.append(median(v))
            return median(v)
        with patch("research.flexed_v8.mobile.median",side_effect=capture):
            select(s,c,OPT)
            for _ in range(6):
                c.update("S1","S1",0.,photo=.9)
            select(s,c,OPT)
        self.assertEqual(observations,[.3,.9])

    def test_paired_profile_requires_same_sealed_history(self):
        from scripts.flexed_v8_mobile_profile import same_inputs
        row=dict(prefix="seal",group="study",arm="flexed",index=4,recalculated={"delay":3.})
        a=dict(snapshots=1,rows=[row])
        self.assertEqual(same_inputs(a,a)["changed_scores"],0)
        self.assertEqual(same_inputs(a,dict(a,rows=[dict(row,recalculated={})]))["changed_scores"],1)
        with self.assertRaises(ValueError):
            same_inputs(a,dict(a,rows=[dict(row,prefix="different")]))
class PairDenominators(unittest.TestCase):
    def test_failed_arms_and_unstarted_positions_never_inflate_speed(self):
        from scripts.flexed_v8_mobile_analysis import paired_history
        def slot(i,k,passed=True):
            t=7. if k=="flexed" else 10.
            return dict(group=str(i),method=k,passed=str(passed),elapsed_s=t,wait_s=3.,dispatched=1,
                        restricted_s=t if passed else 30.,fixed_3_5s=8.,fixed_6s=11.,fixed_9s=14.)
        cases=[slot(1,"original"),slot(1,"flexed"),
               slot(2,"original",False),slot(2,"flexed"),
               slot(3,"original"),slot(3,"flexed",False),
               slot(4,"original",False),slot(4,"flexed",False),
               slot(5,"original",False)]
        sizes={str(i):6 for i in range(1,6)}
        record,=paired_history(cases,sizes)
        self.assertEqual(record["matched"],4)
        self.assertEqual([record[x] for x in ("both","flexed_only","reference_only","neither")],[1]*4)
        self.assertEqual(record["all_slots"]["flexed"]["mean_restricted_s"],18.5)
        self.assertEqual(record["all_slots"]["reference"]["mean_restricted_s"],20.)
        self.assertEqual(record["conditional"]["signs"],[1,0,0])
        self.assertEqual(record["restricted"]["sum_saved_s"],6.)
        self.assertEqual(record["restricted"]["mean_saved_s"],1.5)
        self.assertEqual(record["restricted"]["parts"]["neither"]["sum_saved_s"],0.)
        self.assertEqual(record["restricted"]["parts"]["flexed_only"]["groups"],["2"])
        self.assertAlmostEqual(record["conditional"]["median_ratio_saved"],.3)
        with self.assertRaises(ValueError):
            paired_history(cases+cases,sizes)
class ReviewedNetwork(unittest.TestCase):
    def test_never_release_on_failed_status_or_missing_receipt(self):
        from scripts.flexed_v8_mobile_resume import terminal_disconnect
        ok=dict(output={"records":[]})
        err=dict(type="TransportError",code="network_error",status=None)
        last=dict(error=err,dispatched_monotonic_seconds=6,return_monotonic_seconds=11,effective_timeout_seconds=45)
        def valid(record,outcome=None,n=2):
            return terminal_disconnect(outcome or dict(error=err),[ok,record],n,45)
        self.assertTrue(valid(last))
        self.assertFalse(valid(last,n=3))
        self.assertFalse(valid(dict(last,output=ok)))
        self.assertFalse(valid(last,dict(error=err,external="insufficient_quota")))
        self.assertFalse(terminal_disconnect(dict(error=err),[last],1,45))
        self.assertFalse(terminal_disconnect(dict(error=err),[last,last],2,45))
        for changed in (dict(err,status=401),dict(err,status=429),dict(err,code="timeout"),
                        dict(err,code="subscription_sharing_usage_limit_exceeded"),dict(err,code="authentication_error")):
            self.assertFalse(valid(dict(last,error=changed)))
            self.assertFalse(valid(last,dict(error=changed)))
        self.assertFalse(valid(dict(last,return_monotonic_seconds=90)))
        self.assertFalse(valid(dict(last,return_monotonic_seconds=4)))


    def test_only_503_after_complete_replies_and_precise_clock(self):
        from scripts.flexed_v8_mobile_resume import terminal_unavailable,terminal_disconnect
        ok=dict(output={"records":[]},dispatched_monotonic_seconds=1.,return_monotonic_seconds=5.,
                effective_timeout_seconds=45)
        err=dict(type="TransportError",code="http_error",status=503)
        last=dict(error=err,dispatched_monotonic_seconds=6.,return_monotonic_seconds=11.,effective_timeout_seconds=45)
        result=dict(error=dict(err,trace=[["service",5]]))
        self.assertTrue(terminal_unavailable(result,[ok,last],2,45))
        self.assertFalse(terminal_disconnect(result,[ok,last],2,45))
        for rows in ([last],[last,last],[ok,last,ok],[ok,dict(last,output={})],
                     [ok,dict(last,return_monotonic_seconds=60.)],
                     [ok,dict(last,dispatched_monotonic_seconds=4.)],
                     [ok,dict(last,effective_timeout_seconds=float("nan"))]):
            self.assertFalse(terminal_unavailable(result,rows,len(rows),45))
        self.assertFalse(terminal_unavailable(result,[ok,last],3,45))
        self.assertFalse(terminal_unavailable(dict(result,external="insufficient_quota"),[ok,last],2,45))
        for other in [dict(err,status=s) for s in (None,401,403,429,500,502,504)]+[
                dict(err,code="authentication_error"),dict(err,code="subscription_sharing_usage_limit_exceeded")]:
            self.assertFalse(terminal_unavailable(dict(error=other),[ok,last],2,45))
            self.assertFalse(terminal_unavailable(result,[ok,dict(last,error=other)],2,45))
            self.assertFalse(terminal_unavailable(dict(error=other),[ok,dict(last,error=other)],2,45))


class LocalAttemptLimit(unittest.TestCase):
    def test_limit_is_per_controller_and_never_a_transport_error(self):
        from scripts.flexed_v8_mobile_resume import local_limit
        err=dict(type="ModelAttemptLimitExceeded",code=None,status=None,trace=[["request_budget.py",37]])
        response=dict(output={"action":"record"},dispatched_monotonic_seconds=1.,return_monotonic_seconds=2.)
        record=dict(error=err)
        self.assertTrue(local_limit(record,[response]*2,2,2))
        for x in (dict(record,external=True),dict(error=dict(err,code="insufficient_quota")),
                  dict(error=dict(err,status=429)),dict(error=dict(err,trace=[]))):
            self.assertFalse(local_limit(x,[response]*2,2,2))
        for rows in ([response],[response,{}],[response,dict(response,error={"code":"timeout"})]):
            self.assertFalse(local_limit(record,rows,2,2))
        self.assertFalse(local_limit(record,[response]*2,2,3))

class CommonCohort(unittest.TestCase):
    def test_joint_subset_does_not_replace_failures_or_impute_unsent(self):
        from scripts.flexed_v8_mobile_analysis import common_cohort
        sizes={"a":5,"b":3,"c":3}
        def arm(g,k):
            ok=g!="b" or k!="typefly"
            cap=720 if g=="a" else 540
            return dict(group=g,method=k,passed=str(ok),elapsed_s=10,wait_s=3,body_s=7,
                        service_s=5,overlap_s=2,restricted_s=10 if ok else cap,cap_s=cap,dispatched=1)
        rows=[arm(g,k) for g in ("a","b") for k in ("typefly","srdrone","flexed","original")]
        rows.append(arm("c","original"))
        r=common_cohort(rows,sizes)
        self.assertEqual(r["all_attempts"]["groups"],["a","b"])
        self.assertEqual(r["all_succeeded"]["groups"],["a"])
        self.assertEqual(r["all_attempts"]["methods"]["typefly"]["means"]["restricted_s"],275)
        self.assertEqual(r["all_attempts"]["methods"]["typefly"]["failed"],["b"])
        self.assertEqual(r["missing"]["c"],["srdrone","typefly","flexed"])
        self.assertEqual(common_cohort([rows[-1]],{"c":3})["all_succeeded"]["methods"],{})
        with self.assertRaises(ValueError):
            common_cohort(rows+rows,sizes)
        with self.assertRaises(ValueError):
            common_cohort([dict(rows[0],cap_s=33),*rows[1:]],sizes)
