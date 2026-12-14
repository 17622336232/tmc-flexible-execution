from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from unittest import TestCase

from research.flexed_v8 import remaining_order as policy
from research.flexed_v8.mobile import State
from research.flexed_v8.referee import read
from scripts.flexed_v8_remaining import tours,POINTS,SITES,evaluate
from scripts.flexed_v8_remaining_controls import exercise
from test_flexed_v8_many_released import POSES,evidence
from scripts.flexed_v8_direction_panel import patterns

P=dict(read("config/flexed_v8_pressure_08.json")["policy"],revisit_order=True,match_return_windows=True)
STATE=State(SITES,dict(S1=True,S2=False,S3=True,S4=False,S5=False,S6=True,D3="done"),"D3",0.,610.,10,0,180.)


def prior():
    h=evidence()
    h["mobile"]=[v for v in h["mobile"] if v.get("role")!="D" or v["block"].endswith("/flexed")]
    h["release_routes"]["6"].update({key:dict(groups=1,min=val,max=val,failed=0) for key,val in {
       "D3>D1":5.55,"D3>D6":9.42,"D6>D1":15.2,"D1>D6":14.9,"D6>H":17.,"D1>H":5.3}.items()})
    h["tail_transfers"]={k:dict(seconds=5.5,legs=3) for k in ("D1>D6","D6>D1")}
    h["tail_windows"]=[dict(kind="via",actual="via",onset_s=.01,service_s=5.,images=4,
        launched=True,status="used",group=str(n),arm="control",call=5) for n in range(4)]
    return h


class Remaining(TestCase):
    def test_all_directions_have_one_fresh_measurement(self):
        times=tours()
        self.assertFalse(any(v in patterns().values() for v in times.values()))
        keys=[x for v in times.values() for x in zip(["S6"]+v,v+["H"])]
        self.assertEqual(len(set(keys)),42)
        self.assertTrue(set(permutations(POINTS,2))<=set(keys))

    def test_exact_two_released_and_paid_until_home(self):
        self.assertEqual(policy.targets(STATE),("D6","D1"))
        proof=policy.reserve(STATE,P)
        self.assertEqual((proof["sends"],proof["motion"],proof["seconds"]),(6,112.,442.))
        self.assertEqual([v["legs"] for v in proof["branches"]],[10,9])
        for s in (replace(STATE,motion_left=112.),replace(STATE,remaining=442.),
                  replace(STATE,sends=5),replace(STATE,age=.001),replace(STATE,shutter=False),
                  replace(STATE,at="S3"),replace(STATE,remaining=float("nan")),
                  replace(STATE,facts=dict(STATE.facts,D3="")),replace(STATE,facts=dict(STATE.facts,D2="excess")),
                  replace(STATE,facts=dict(STATE.facts,S6=None)),replace(STATE,facts=dict(STATE.facts,S2=True))):
            self.assertFalse(policy.reserve(s,P)["ok"])

    def test_cost_disagreement_and_unmatched_or_denied_directions(self):
        h=prior()
        def choose(mode="flexed",hist=h,**more):
            return policy.choose(STATE,"D1",POSES,hist,dict(P,**more),mode)
        ch=choose()
        self.assertEqual(ch["selected"],"D6")
        self.assertEqual(ch["price"]["window"]["availability"],.75)
        self.assertEqual(choose("nearest")["selected"],"D1")
        self.assertEqual(choose("shortest")["selected"],"D6")
        self.assertEqual(choose(ordering_extra_risk=.02)["selected"],"D1")
        self.assertEqual(choose(compute_ms=0.)["selected"],"D1")
        for flag in ("nearest","shortest","home-last","flexed"):
            self.assertEqual(choose(flag)["proof"],ch["proof"])
        for missing in ("D1>D6","D6>H","D3>D1","D6>D1","D3>D6","D1>H"):
            bad=deepcopy(h)
            del bad["release_routes"]["6"][missing]
            self.assertEqual(choose(hist=bad)["selected"],"D1")
        for missing in ("one_way","duplicate","sparse","late","lost"):
            bad=deepcopy(h)
            if missing=="one_way":
                bad["tail_transfers"]["D1>D6"]["legs"]=1
            if missing=="duplicate":
                bad["tail_windows"]*=2
            if missing=="sparse":
                bad["tail_windows"].pop()
            if missing=="late":
                bad["tail_windows"][0]["onset_s"]=5.
            if missing=="lost":
                bad["tail_windows"][0]["status"]="timeout"
            self.assertIsNone(choose(hist=bad)["price"]["window"])

    def test_both_arms_obey_new_instructions_and_recheck_passage(self):
        h=prior()
        for case in ("normal","no-order","no-delay","urgent","cancel","cancel-delay","pinned","blocked","expiry","high-risk"):
            v=exercise(h,"D3","D1","D6",case=case)
            self.assertTrue(v["complete"])
            self.assertEqual(v["fields"],9)
            self.assertEqual(v["visits"][0],"D3")
            self.assertEqual(v["applied"],case=="normal")
            self.assertEqual(v["visits"][1],"D6" if case=="normal" else "D1")
        self.assertEqual(exercise(h,"D3","D1","D6",mode="nearest")["visits"][1],"D1")
        self.assertEqual(exercise(h,"D3","D1","D6",mode="shortest")["visits"][1],"D6")

    def test_full_charge_and_symmetric_missing_edge(self):
        p=dict(at="D3",suggested="D1",other="D6",choices=dict(matched="D6",nearest="D1"))
        edges={tuple(k.split(">")):dict(elapsed=v["min"],first_s=3.,planned="S4",actual="S4")
               for k,v in prior()["release_routes"]["6"].items()}
        for mode,charge in (("serial",0.),("direct",0.),("first-leg",3.)):
            v=evaluate(p,edges,.3,6.,mode)
            self.assertAlmostEqual(v["elapsed"]["matched"],9.42+15.2+5.3+.6+12.-charge)
            self.assertAlmostEqual(v["elapsed"]["nearest"],5.55+14.9+17.+.6+12.-charge)
        edges.pop(("D6","D1"))
        self.assertFalse(evaluate(p,edges,.3,6.,"serial")["available"])
class HistoricalCuts(TestCase):
    def test_post_receipt_cut_does_not_approve_a_changed_or_advanced_leg(self):
        from scripts.flexed_v8_loop_contrast import held_order_boundary
        p=dict(step=1,event="remaining-order",at="D3",source="observed",suggested="D1",selected="D1",due=["D6","D1"])
        log=[dict(event="receipt",call=1,t=14.,accepted=["D3"],remaining=["D1","D6"],violations=[],conflict=[])]
        q=[dict(input=dict(current_image_id="observed",geometry=dict(station="D3")),
            output=dict(action=dict(type="move",goal="D1")),dispatched_monotonic_seconds=11.,
            return_monotonic_seconds=13.99),dict(dispatched_monotonic_seconds=21.)]
        body=[(15.,17.,"move","via-S2"),(17.1,20.,"move","D1")]
        def check(a=p,b=body,c=log):
            return held_order_boundary(a,c,q,b)
        self.assertEqual(check(),[dict(t=15.,post_receipt=True)])
        self.assertFalse(check(dict(p,selected="D6")))
        self.assertFalse(check(dict(p,source="different")))
        self.assertFalse(check(b=body[:1]))
        self.assertFalse(check(b=[(12.,14.,"photo","D3")]+body))
        self.assertFalse(check(c=log*2))
        self.assertFalse(check(c=[dict(log[0],accepted=[])]))
        self.assertFalse(check(c=[dict(log[0],remaining=["D1"])]))
        self.assertFalse(check(b=[(17.,22.,"move","D1")]))
        self.assertFalse(check(b=[(15.,17.,"move","D6")]+body[1:]))
class PartialMotion(TestCase):
    def test_actual_interface_keeps_last_confirmed_site(self):
        from scripts.flexed_v8_remaining_controls import late_stop
        r=late_stop()
        self.assertEqual(r["last"],"S5")
        self.assertEqual(r["last"],r["measured"])
        self.assertEqual(r["events"],[["move_start","via-S5"],["move_end","via-S5"]])

    def test_fund_restoration_return_and_both_readings(self):
        v=policy.recovery(STATE,"D1","D6","S5",P)
        self.assertEqual(v["restore"][0]["legs"],13)
        self.assertEqual(v["restore"][0]["motion"],139)
        self.assertEqual(v["restore"][0]["seconds"],469.75)
        self.assertEqual((v["motion"],v["seconds"]),(157,488.25))
        for bad in (replace(STATE,motion_left=157.),replace(STATE,remaining=488.25),
                    replace(STATE,sends=5),replace(STATE,facts=dict(STATE.facts,S1=False))):
            self.assertFalse(policy.recovery(bad,"D1","D6","S5",P)["ok"])
        self.assertFalse(policy.recovery(STATE,"D1","D6","S3",P)["ok"])
        self.assertFalse(policy.recovery(STATE,"D1","D6","D6",P)["ok"])

    def test_post_landing_refusal_restores_or_marks_incomplete(self):
        for mode in ("matched","shortest"):
            r=exercise(prior(),"D3","D1","D6",mode,case="late-block")
            self.assertTrue(r["complete"])
            self.assertTrue(r["proposed"])
            self.assertFalse(r["applied"])
            self.assertEqual(r["visits"],["D3","D3","D1","D6"])
            self.assertEqual(r["asked"][-3:],[["D3"],["D1"],["D6"]])
            self.assertEqual(r["outcomes"][-1]["event"],"remaining-order-restored")
            with self.assertRaisesRegex(ValueError,"Cannot restore"):
                exercise(prior(),"D3","D1","D6",mode,case="no-return")

    def test_all_monotone_intermediate_stops_can_be_undone(self):
        count=0
        for start,b,c in permutations(POINTS,3):
            facts={k:"D"+k[1:] in (start,b,c) for k in SITES}
            state=replace(STATE,at=start,facts=dict(facts,**{start:"known"}),remaining=700.,motion_left=235.)
            gap=lambda k:abs(int(k[1:])-int(c[1:]))
            def chain(at,visits,record):
                nonlocal count
                for st in SITES:
                    if gap(st)>=gap(at):
                        continue
                    cert=record or policy.recovery(state,b,c,st,P)
                    self.assertTrue(cert["ok"])
                    k=len(visits)+1
                    back=abs(int(st[1:])-int(start[1:]))+1
                    normal=abs(int(start[1:])-int(b[1:]))+abs(int(c[1:])-int(b[1:]))+2
                    r=next(v for v in cert["restore"] if v["site"]==st)
                    self.assertGreaterEqual(r["legs"],k+back+normal)
                    self.assertGreaterEqual(cert["motion"],(k+back+normal)*9+22)
                    self.assertGreaterEqual(cert["seconds"],(k+back+normal)*9.25+6*54.5+22.5)
                    count+=1
                    chain(st,visits+[st],cert)
            chain(start,[],None)
        self.assertGreater(count,120)
class Auditing(TestCase):
    def test_arrival_and_recovery_have_different_credit(self):
        from scripts.flexed_v8_mobile_integrity import remaining_checks
        cfg=dict(policy=P,motion_budget=240,deadline=720,per_arm=14)
        receipt={1:dict(accepted=["S1","S6"],source_ids=["one","six"]),
                 2:dict(accepted=["D3"],remaining=["D6","D1"],source_ids=["here"],t=11.01,
                        offer=SITES,violations=[],conflict=[])}
        calls=[dict(output=dict(records=[dict(object_id=k,facts=dict(cracked=True),evidence_image_id=v)
                                for k,v in (("S1","one"),("S6","six"))])),
               dict(input=dict(current_image_id="here",geometry=dict(station="D3"),
                               scene_conditions=dict(service_poses=POSES)),
                    output=dict(action=dict(type="move",goal="D1"),
                             records=[dict(object_id="S3",facts=dict(asset_id="value"),evidence_image_id="here")]),
                    dispatched_monotonic_seconds=5.,return_monotonic_seconds=11.)]
        grant=dict(event="work-update",scope=SITES,on_order=True,on_owed=True,many_order=True)
        info=dict(event="remaining-order",step=2,at="D3",selected="D6",suggested="D1",first_leg="S5",
                  source="here",due=["D6","D1"],releases=dict(D6="six",D1="one"),t=11.02,compute_s=.004,
                  proof=policy.recovery(STATE,"D1","D6","S5",P))
        log=[dict(grant,call=1),dict(grant,call=2),info,
             dict(event="remaining-order-arrived",step=2,site="D6",t=21.01)]
        body=[(11.04,17.,"move","via-S5"),(17.01,21.,"move","D6"),(21.02,21.5,"photo","D6")]
        grade=dict(strict=True,evidence=dict(D6=dict(camera=21.02,call=3)))
        def check(entries=log,trace=body):
            return remaining_checks(entries,calls,trace,receipt,cfg,grade,0.)[0]
        self.assertTrue(check()["delivered"])
        undo=log[:3]+[dict(event="remaining-order-restored",step=2,at="D3",t=21.01)]
        r=check(undo,body[:1]+[(17.01,21.,"move","D3")])
        self.assertTrue(r["restored"])
        self.assertFalse(r["delivered"])
        for i,bad in ((0,dict(on_order=False)),(1,dict(on_owed=False)),(2,dict(source="later")),
                      (2,dict(proof=dict(info["proof"],motion=139.))),
                      (2,dict(proof=dict(info["proof"],seconds=469.75))),
                      (2,dict(releases=dict(D1="six",D6="one"))),(3,dict(site="D1"))):
            changes=deepcopy(log)
            changes[i].update(bad)
            with self.assertRaises(ValueError):
                check(changes)
        for trace in (body[1:],body[:1]+[(17.001,17.003,"photo","S5")]+body[1:],
                      body[:2]+[(21.02,21.5,"photo","D1")]):
            with self.assertRaises(ValueError):
                check(log,trace)
