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
        self.assertEqual(audit["individual_false_positive"],75)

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
