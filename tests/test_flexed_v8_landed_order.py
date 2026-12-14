"""Price and execution tests with synthetic images, clocks and responses."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.landed_order import choose
from research.flexed_v8.paired_return import events
from research.flexed_v8.return_join import benefit
from research.flexed_v8.referee import read
from scripts.flexed_v8_rejoin_controls import check
from test_flexed_v8_return_join import history,S as PENDING
from test_flexed_v8_many_released import S,evidence,POSES

CFG=read("config/flexed_v8_mobile_17.json")
OPT=dict(CFG["policy"],price_future_order=True,pair_read_clocks=True)
OLD=(False,False,True)
STATE=replace(S,at="S4",facts={k:k in ("S3","S6") for k in S.order})


def paired():
    h=evidence()
    h["read_pairs"]=[dict(layout=str(i),block="b",call=1,times=[5.,5.2],status="complete")
                     for i in range(12)]
    h["two_released"]=[dict(group=str(i),duration=5.,status="continues") for i in range(12)]
    h["legs"].extend([dict(meters=4.1,seconds=5.6,returning=False),
                      dict(meters=2.2,seconds=3.8,returning=False)]*6)
    r={"S4>D3":3.8,"S4>D6":5.6,"D3>H":7.6,"D6>H":17.,
       "D6>S4":5.6,"D6>D3":9.4,"D5>D2":9.4}
    h["release_routes"]["6"].update({k:dict(min=v,max=v,groups=4,n=5) for k,v in r.items()})
    return h


class Price(TestCase):
    def test_same_text_new_release_no_common_suffix(self):
        h=history()
        for row in h["return_instructions"]:
            row.update(triggered=0)
        opt=dict(OPT,order_at_dispatch=True)
        self.assertEqual(benefit(PENDING,"S4",h,opt)["why"],"measured")
        h["return_instructions"][0]["triggered"]=1
        self.assertEqual(benefit(PENDING,"S4",h,opt)["why"],"unpriced-future-order")
        self.assertEqual(benefit(PENDING,"S4",h,dict(opt,order_at_dispatch=False))["why"],"measured")
        del h["return_instructions"][0]["triggered"]
        self.assertEqual(benefit(PENDING,"S4",h,opt)["risk_upper"],1.)

    def test_different_prices_and_authority_change_action(self):
        h=paired()
        def pick(s=STATE,mode="flexed",**opt):
            return choose(s,"D3",POSES,h,dict(OPT,**opt),mode)
        self.assertEqual(pick(mode="nearest")["selected"],"D3")
        self.assertEqual(pick(mode="home-last")["selected"],"D6")
        self.assertEqual(pick()["selected"],"D6")
        self.assertEqual(pick(ordering_extra_risk=1e-5)["selected"],"D3")
        self.assertEqual(pick(split_transit=False)["selected"],"D3")
        self.assertEqual(pick(replace(STATE,sends=5))["selected"],"D3")
        original=pick()["price"]["gain_s"]
        for r in h["read_pairs"]:
            r["times"]=[12.,12.]
        # Two slow reads can still favor a shorter home leg. If the
        # first and second clocks differ, switching order can lose the
        # one block long enough to absorb the outbound segment.
        self.assertLess(pick()["price"]["gain_s"],original)
        self.assertEqual(pick()["selected"],"D6")
        for r in h["read_pairs"]:
            r["times"]=[12.,1.]
        self.assertEqual(pick()["selected"],"D3")
        self.assertEqual(pick(mode="home-last")["selected"],"D6")
        h["read_pairs"][0]["status"]="unsupported"
        self.assertNotEqual(pick()["why"],"whole-return")

    def test_pair_alignment_failure_and_zero_support(self):
        rows=paired()["read_pairs"]
        def price():
            return events(5.,8.,10.,.3,.4,5.,5.,rows,OPT)
        earlier=price()
        for q in rows:
            q.update(times=[5.,1.])
        x=price()
        self.assertLess(x["gain_s"],earlier["gain_s"])
        self.assertEqual(x["sensitivities"]["slot"],earlier["sensitivities"]["slot"])
        rows[0].update(times=[45.],status="timeout")
        self.assertEqual(price()["interruptions"],1)
        rows.append(deepcopy(rows[-1]))
        self.assertEqual(price()["why"],"invalid-pair")
        rows.pop()
        for i,row in enumerate(rows):
            row.update(block=str(i),layout="same")
        self.assertEqual(price()["why"],"insufficient-pairs")


class Arrival(TestCase):
    def test_real_feedback_and_adversarial_audit(self):
        for repair in ("same","reissue","twice"):
            q=check(paired(),repair,older=OLD,arrival="home-last",challenge=True)
            self.assertTrue(q["complete"],q)
            self.assertEqual(len(q["challenges"]),13)
            self.assertEqual((q["raw_target"],q["observed_target"]),("D3","D6"))
            self.assertEqual(q["audit"][0]["delivered"],repair=="same")
            self.assertEqual(q["order_applied"],["D6"])

    def test_denied_late_or_uncertain_never_claims_adoption(self):
        for case in ("late","changed-map","unavailable","in-flight"):
            q=check(paired(),case,older=OLD,arrival="home-last")
            self.assertNotIn("rejected",q)
            self.assertEqual(q["complete"],case!="in-flight")
            self.assertEqual(q["order_applied"],[])
            log=q["landing"][0]
            self.assertEqual(log["proposed"],"D6")
            self.assertEqual(log["selected"],None if case=="in-flight" else "D3")
            if case=="late":
                self.assertGreater(log["compute_s"],.04)
                self.assertEqual(log["why"],"calculation-limit")
            if case=="in-flight":
                self.assertTrue(q["audit"][0]["unconfirmed"])
                self.assertFalse(q["audit"][0]["delivered"])

    def test_grant_does_not_extend_to_missing_urgent_or_late(self):
        for case in ("same","one-time","same-revoked","same-urgent","cancel-order",
                     "withdraw","urgent","local","missing"):
            v=check(paired(),case,older=OLD,arrival="home-last",grant=case not in ("same","one-time"))
            self.assertNotIn("rejected",v)
            self.assertTrue(v["complete"],v)
            self.assertFalse(v["order_applied"])
            self.assertFalse(v["landing"])
class DirectedPieces(TestCase):
    def test_require_a_complete_translation_and_independent_local_support(self):
        from research.flexed_v8.leg_transfer import estimate
        h=paired()
        routes=h["release_routes"]["6"]
        evidence=lambda t,n=5,groups=3:dict(min=t,max=t,n=n,groups=groups,failed=0)
        routes["D6>D2"]=evidence(11.2,2,1)
        routes["D5>S3"]=evidence(5.9)
        routes["S4>D2"]=evidence(5.6)
        def evaluate(on=True):
            return estimate("D5","D1",STATE.order,POSES,h,dict(OPT,price_directed_parts=on))
        self.assertIsNone(evaluate(False)["stress_s"])
        output=evaluate()
        self.assertEqual(output["via"],["D5","S3","D1"])
        self.assertGreaterEqual(output["stress_s"],12.)
        del routes["S4>D2"]
        self.assertIsNone(evaluate()["stress_s"])
        routes["S4>D2"]=evidence(5.6,7,1)
        self.assertIsNone(evaluate()["stress_s"])
        routes["S4>D2"]=evidence(5.6)
        routes["D5>S3"]["failed"]=1
        self.assertIsNone(evaluate())
        routes["D5>S3"]["failed"]=0
        del routes["D6>D2"]
        self.assertIsNone(evaluate()["stress_s"])
