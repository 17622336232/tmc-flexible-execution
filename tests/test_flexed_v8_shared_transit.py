"""One shared waypoint, no movement authority from an unresolved read."""
from copy import deepcopy
from dataclasses import replace
from itertools import product
from types import SimpleNamespace as Obj
from unittest import TestCase

from research.flexed_v8.shared_transit import candidates,capacity,price,choose
from research.flexed_v8.mobile import State
from research.flexed_v8.referee import read
from scripts.flexed_v8_shared_route import exercise,validate
from test_flexed_v8_many_released import SITES,evidence

P=dict(read("config/flexed_v8_pressure_07.json")["policy"],shared_transit=True)
S=State(SITES,{k:k in ("S1","S3","S6") for k in SITES},"D6",.002,618.,10,3,180.)


def history():
    h=evidence()
    h["many_read_updates"]=[dict(group=str(i),arm="real",call=4,count=3,images=3,
                      duration=5.4,status="continue") for i in range(6)]
    return h


class Unit(TestCase):
    def test_two_branches_reserve_every_follow_up(self):
        self.assertEqual(candidates(S),("D3","D1"))
        v=capacity(S,"S4",P)
        self.assertTrue(v["ok"])
        self.assertEqual(v["sends"],7)
        self.assertGreater(v["motion"],v["branches"]["continue"]["motion"])
        for x in (replace(S,sends=v["sends"]-1),replace(S,age=P["service_bound"]),
                  replace(S,remaining=v["seconds"]),replace(S,motion_left=v["motion"]),
                  replace(S,facts=dict(S.facts,S3=None)),replace(S,facts=dict(S.facts,S6=False))):
            self.assertFalse(capacity(x,"S4",P)["ok"])
        self.assertFalse(capacity(S,"H",P)["ok"])
        self.assertFalse(capacity(S,"D3",P)["ok"])

    def test_history_cannot_authorize_and_must_match_width_and_age(self):
        samples=history()["many_read_updates"]
        def q(s,obs):
            return price(obs,s,5.6,5.7,.04,4)
        self.assertGreater(q(S,samples)["gain_s"],0)
        self.assertLess(q(replace(S,age=5.),samples)["gain_s"],0)
        self.assertEqual(q(replace(S,images=4),samples)["alive"],0)
        self.assertEqual(q(S,samples[:3])["why"],"not-enough-layouts")
        self.assertEqual(q(S,samples+samples)["why"],"invalid-sample")
        self.assertEqual(q(S,[dict(r,status="timeout",duration=45.) for r in samples])["failed"],6)
        bad=replace(S,sends=5)
        for m in ("flexed","without-history"):
            self.assertEqual(choose(bad,"S4",None,P,m)["selected"],"wait")

    def test_receipt_and_dispatch_guards_in_controller(self):
        for name in ("different","continue","miss","miss-then-move","one-direct","cancel",
                     "cancel-return","absent","finished","overrun","reversals","unsupported"):
            h=history()
            for m in ("flexed","without-history"):
                with self.subTest(name=name,method=m):
                    d=exercise(h,P,m,name)
                    self.assertTrue(d["completed"])
                    self.assertEqual(d["fields"],9)
                    e=[v["event"] for v in d["events"]]
                    must=(name not in ("one-direct","absent","finished","overrun")
                             and (m!="flexed" or name not in ("reversals","unsupported")))
                    self.assertEqual("common-route-start" in e,must)
                    self.assertEqual("common-route-restored" in e,name in ("miss","miss-then-move","cancel","cancel-return"))
                    if name=="different":
                        self.assertEqual(d["events"][-1]["target"],"D1")
                    if must:
                        self.assertEqual([v["first"] for v in d["events"][0]["probes"]],["S4","S4"])

    def test_trace_rejects_unsupported_credit(self):
        proof=capacity(S,"S4",P)
        info=dict(step=4,at="D6",via="S4",members=["D3","D1"],initial="D3")
        plan=dict(info,event="common-route-choice",selected="transit",t=21.01,age=S.age,
                  proof=proof,probes=[dict(goal=k,t=21.006,first="S4") for k in info["members"]])
        grant=dict(event="work-update",t=20.,call=3,many_order=True,on_order=True,on_owed=True)
        log=[plan,grant,dict(grant,t=25.001,call=4),dict(info,event="common-route-start",t=21.02),
             dict(info,event="common-route-end",t=26.4),
             dict(info,event="common-route-continued",t=26.5,source="here",target="D1")]
        rec={3:dict(t=20.,offer=SITES,remaining=["D6","D1","D3"]),
             4:dict(accepted=["D6"],remaining=["D1","D3"])}
        response=dict(input=dict(geometry=dict(station="D6"),current_image_id="here",
                    scene_conditions=dict(service_poses={"D1":{}})),
                    output=dict(action=dict(type="move",goal="D1")))
        cfg=dict(policy=P,per_arm=14,deadline=720,motion_budget=240)
        grade=dict(strict=True,evidence=dict(D6=dict(source="here",call=4),D1=dict(camera=35.,call=5)))
        body=[(12.,13.,"photo","S4"),(21.021,26.39,"move","via-S4"),
              (26.7,34.99,"move","D1"),(35.,35.5,"photo","D1")]
        def check(events,actions=body):
            return validate(events,{4:(21.,25.)},actions,cfg,grade,rec,[{}, {}, {},response],0.)
        self.assertTrue(check(log)[0]["delivered"])
        for extra in ((26.4,26.41,"photo","S4"),(26.42,26.48,"move","D3"),
                      (26.55,26.63,"move","D3"),(26.55,26.63,"photo","S4")):
            with self.assertRaises(ValueError):
                check(log,body[:2]+[extra]+body[2:])
        reset=log[:-1]+[dict(info,event="common-route-restore",origin="D6",t=26.5),
                         dict(info,event="common-route-restored",origin="D6",t=35.)]
        self.assertTrue(check(reset,body[:2]+[(27.,34.,"move","D6")])[0]["reverted"])
        with self.assertRaises(ValueError):
            check(reset,body[:2]+[(27.,28.,"move","D1"),(28.,34.,"move","D6")])
        for n,update in ((0,dict(probes=plan["probes"][:1])),(0,dict(proof=dict(proof,sends=2))),
                         (1,dict(on_order=False)),(2,dict(on_owed=False)),(3,dict(t=25.)),
                         (5,dict(t=24.)),(5,dict(target="D3"))):
            corrupted=deepcopy(log)
            corrupted[n].update(update)
            with self.assertRaises(ValueError):
                check(corrupted)
class MeasuredSyntheticMovement(TestCase):
    def test_preemption_cannot_create_free_motion(self):
        from unittest.mock import patch
        from time import sleep
        from scripts.flexed_v8_turn_boundary import Corridor,check
        from test_flexed_v8_return_join import history
        base=Corridor.move
        def slow(self,site,**kw):
            if site=="S4":
                sleep(.004)
            return base(self,site,**kw)
        with patch.object(Corridor,"move",slow):
            for where in ("held-first","move-S4","move-S6"):
                q=check(history(),where,"urgent",fix=True,reprice=True)
                self.assertTrue(q["complete"])
                self.assertEqual(len(q["rejected"]),12)
