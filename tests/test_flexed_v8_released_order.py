from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import State,Ledger
from research.flexed_v8.released_order import choose,capacity,delegated
from test_flexed_v8_fronts import OPT
from test_flexed_v8_survey_loop import SITES,POSES,SURVEY,record
from test_flexed_v8_sweep import history


ST=State(SITES,{s:s in ("S2","S6") for s in SITES},"S6",0.,660.,11,3,200.)
OPT=dict(OPT,released_order=True,sparse_return_stress=True)


def evidence():
    measured={"S6>D2":11.,"S6>D6":2.8,"D2>H":6.,"D6>H":17.,
              "S6>S4":5.4,"D6>S4":5.6,"S4>D2":5.6}
    h=history(duration=5.5,t=6.7)
    h.update(last_front_overlap=[dict(group=str(i),duration=7.,count=6,overlap_s=2.) for i in range(6)],
             triple_surveys=[dict(ok=True,sources=[1,2,3],duration=7.) for _ in range(5)],
             release_routes={"6":{k:dict(min=v,max=v,groups=2) for k,v in measured.items()}})
    return h


class Order(TestCase):
    def test_consent_is_not_retroactive(self):
        old=Intention(SITES,True,True,True)
        grant=dict(SURVEY,on_owed="on_return",on_order="any_released")
        yes=old.update(SITES,dict(work=grant),ST.facts,False)
        l=Ledger(SITES,"a")
        l.offer=SITES
        rows=[record(k,v,k) for k,v in ST.facts.items()]
        l.accept(dict(records=rows),{k:dict(epoch="a",key=k,received=.1,sha256=k) for k in ST.order},.2)
        def ok(then=yes,now=yes,goal="D2",reply=None,**extra):
            return delegated(then,now,l,dict(type="move",goal=goal,**extra),reply or {},"S6",goal,.21)
        self.assertTrue(ok())
        self.assertFalse(ok(old))
        self.assertFalse(ok(now=old))
        self.assertFalse(ok(now=yes.update(SITES,dict(work=dict(grant,on_order="cancel")),ST.facts,False)))
        self.assertFalse(ok(now=yes.update(SITES,dict(work=dict(grant,sweep=["D2","D6"])),ST.facts,False)))
        self.assertFalse(ok(now=replace(yes,on_owed=False)))
        self.assertFalse(ok(goal="D1"))
        self.assertFalse(ok(immediate=True))
        self.assertFalse(ok(reply={"report":{"outcome":"accepted"}}))
        l.released["S2"]=.4
        self.assertFalse(ok())
        l.released["S2"]=.2
        l.conflict.add("S2")
        self.assertFalse(ok())

    def test_whole_completion(self):
        w=capacity(ST,"D6",OPT)
        self.assertEqual(w["sends"],6)
        for s in (replace(ST,remaining=w["seconds"]),replace(ST,sends=5),
                  replace(ST,motion_left=w["motion"]),replace(ST,shutter=False),
                  replace(ST,facts=dict(ST.facts,S4=None)),replace(ST,age=.1)):
            self.assertFalse(capacity(s,"D6",OPT)["ok"])
        h=evidence()
        def decision(mode="flexed",**more):
            return choose(ST,"D2",POSES,h,dict(OPT,**more),mode)["selected"]
        self.assertEqual(decision(),"D6")
        edges=h["release_routes"]["6"]
        edges["S6>D2"]["groups"]=1
        self.assertEqual(decision(sparse_return_stress=False),"D2")
        self.assertEqual(decision(),"D6")
        edges["D6>S4"]["max"]=23.
        self.assertEqual(decision(),"D2")
        self.assertEqual(decision("without-history"),"D6")
        edges["D6>S4"]["max"]=5.6
        edges["D6>S4"]["failed"]=1
        self.assertEqual(decision(),"D2")
        self.assertEqual(decision("without-history",compute_ms=0.),"D2")

    def test_delayed_omission_preserves_all_three_attempts(self):
        from scripts.flexed_v8_order_controls import delay_boundary
        from research.flexed_v8.transit import capacity as intermediate
        s=replace(ST,at="D6",remaining=389.75,sends=5)
        self.assertTrue(intermediate(s,"D2","S4",OPT)["ok"])
        self.assertFalse(intermediate(s,"D2","S4",OPT,repairs=3)["ok"])
        self.assertEqual(delay_boundary(evidence(),405.)["released_orders"][0]["why"],"time")
        for available,launched in ((389.75,False),(550.,True)):
            result=delay_boundary(evidence(),600. if launched else 405.75,available)
            self.assertTrue(result["complete"])
            branch=result["transits"]
            self.assertEqual(branch[0]["proof"]["retained_repairs"],3)
            self.assertEqual(any(e["event"]=="transit-restore" for e in branch),launched)
            self.assertEqual(result["questions"][-5:],[["D6"]]*4+[["D2"]])

    def test_real_loop_and_unmodified_fallback(self):
        from scripts.flexed_v8_order_controls import run
        for k in ("allow","missing","cancel","immediate","pinned","disabled"):
            row=run(evidence(),2,6,k)
            self.assertTrue(row["complete"],row)
            self.assertEqual(row["order"][-3:],["D6","D2","H"] if k=="allow" else ["D2","D6","H"])
