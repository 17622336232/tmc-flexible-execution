from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8 import many_released as many,insert_ready as waiting
from research.flexed_v8.mobile import Costs,State
from scripts.flexed_v8_density_clocks import finish,cross
from scripts.flexed_v8_many_controls import exercise
from scripts.flexed_v8_intervening_checks import failure
from test_flexed_v8_role_timing import corpus,POSES
from test_flexed_v8_released_order import OPT,SITES

S=State(SITES,{k:int(k[1:]) in (1,3,4,6) for k in SITES},"S6",0.,680.,11,4,217.)
OPEN=replace(S,at="D3",remaining=660.,motion_left=207.,sends=10,images=3,age=.01)


def evidence():
    h=deepcopy(corpus())
    h["legs"]=h["legs"]*5
    h["mobile"].extend(dict(block=str(i)+"/flexed",duration=5.,outcome=True,role="D",status="complete",n=n)
                       for i in range(12) for n in (3,4))
    h.update(leg_span=4.5)
    return h

class ManyTests(TestCase):
    def test_every_required_id_and_joint_limits(self):
        ids=many.available(S)
        self.assertEqual(ids,("D6","D4","D3","D1"))
        p=many.booking(S,ids,OPT)
        self.assertEqual((p["ok"],p["seconds"],p["motion"],p["sends"]),(True,541.75,103.,8))
        self.assertFalse(many.booking(S,ids[:-1],OPT)["ok"])
        for attr,value in [("remaining",541.75),("motion_left",103.),("sends",7),
                ("facts",dict(S.facts,D5="unreleased")),("facts",dict(S.facts,S6=None))]:
            self.assertFalse(many.booking(replace(S,**{attr:value}),ids,OPT)["ok"])
        stable=many.flight_reserve(OPEN,"D4",OPT)
        self.assertTrue(stable["ok"])
        self.assertEqual(stable["sends"],7)
        self.assertFalse(many.flight_reserve(replace(OPEN,sends=6),"D4",OPT)["ok"])
        self.assertEqual(many.protect(replace(OPEN,sends=6),
            dict(selected="backtrack",target="D4",compute_s=0.,proof={}),3,OPT)["selected"],"wait")

    def test_role_specific_shared_clocks(self):
        for x in (0.,4.,8.):
            for y in (0.,3.,6.,10.):
                for flag in (True,False):
                    observed=min(max(x,t)- (max(t,y) if flag else t+y)
                              for t in (3.,3.5,4.,4.5,5.,5.5,6.,6.5,7.))
                    self.assertAlmostEqual(many.simultaneous(x,y,3.,7.,flag),observed)
        h=evidence()
        for key,t in {"S6>D3":9.3,"D1>H":5.4,"D3>H":7.5}.items():
            h["release_routes"]["6"][key]=dict(min=t,max=t,groups=5)
        p=many.choose(S,"D3",POSES,h,OPT,"flexed")["price"]
        self.assertEqual(p["unconfirmed_jumps"],(True,False,True))
        self.assertEqual(p["trials"],6)
        self.assertEqual(p["gain_s"],min(p["sensitivities"][name+"_blocked"] for name in ("identity","slot")))
        for name in ("identity","slot"):
            a=[p["sensitivities"][name+"_"+t] for t in ("full","lost_one","blocked","serial")]
            self.assertEqual(a,sorted(a,reverse=True))

    def test_insertion_is_priced_from_actual_time(self):
        proof=waiting.recovery(OPEN,OPT)
        self.assertEqual((proof["sends"],proof["motion"],proof["seconds"]),(7,175.,600.24))
        for attr,val in (("motion_left",175.),("remaining",600.24),("sends",6),
                         ("facts",dict(OPEN.facts,S4=False)),("age",48.)):
            self.assertFalse(waiting.recovery(replace(OPEN,**{attr:val}),OPT)["ok"])
        c=Costs(POSES,evidence())
        self.assertGreater(waiting.value(OPEN,c,OPT)["gain_s"],0.)
        self.assertLess(waiting.value(replace(OPEN,age=4.95),c,OPT)["gain_s"],0.)
        self.assertEqual(waiting.value(replace(OPEN,age=5.),c,OPT)["why"],"no-history")
        self.assertLess(waiting.value(OPEN,c,dict(OPT,insert_extra_risk=.02))["gain_s"],0.)
        self.assertNotIn("D4",OPEN.facts)

    def test_permission_and_paid_reversal(self):
        def sample(k,**opts):
            return exercise(evidence(),(1,3,4,6),3,"flexed",k,delay=.055,**opts)
        r=sample("from-archive")
        self.assertTrue(r["complete"])
        self.assertEqual(r["insertions"][-1]["event"],"intervening-adopt")
        self.assertEqual(r["insertions"][-1]["requested"],"D1")
        self.assertEqual(r["route"][7:10],["D3","D4","D6"])
        for key in ("late-immediate","late-revoke","late-cancel"):
            v=sample(key)
            self.assertTrue(v["complete"])
            self.assertEqual(v["insertions"][-1]["event"],"intervening-restored")
            self.assertEqual(v["route"][7:11],["D3","D4","D3","D1"])
        for key in ("legacy","blocked","no-consent","urgent"):
            v=sample(key)
            self.assertTrue(v["complete"])
            if key!="urgent":
                self.assertFalse(any(e["event"]=="intervening-adopt" for e in v["insertions"]))
        self.assertFalse(sample("from-archive",disable_released_order=True)["insertions"])

    def test_position_and_camera_are_distinct(self):
        for reason in ("revoke","repeat","raise","missing","in-flight"):
            case=failure(evidence(),reason)
            self.assertTrue(case["restored"],case)
            self.assertNotIn("next-photo-D4",case["events"])
            if reason=="raise":
                self.assertEqual(case["outcome"],"service-error")

    def test_equal_physical_route(self):
        seq=("a","b","c","d")
        x={k:6. for k in seq}
        y={"a+b":6.,"c+d":6.}
        legs=[5.,4.,5.]
        grid=cross(seq,legs,y,x)
        self.assertEqual(grid["costs"]["1111"]["seconds"],24.)
        self.assertEqual(grid["costs"]["22"]["seconds"],22.)
        self.assertEqual(finish(seq,legs,x,(False,False),0.)["seconds"],38.)
        self.assertAlmostEqual(grid["if_both_reduced"],1.2)
