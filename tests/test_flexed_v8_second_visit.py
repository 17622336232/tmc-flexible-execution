"""The second camera action is not licensed by its predicted result."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,skipUnless
from time import perf_counter

from research.flexed_v8 import second_visit as step
from research.flexed_v8.paired_choice import Plan,Window
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Costs
from research.flexed_v8.scalar_history import calibration
from research.flexed_v8.scalar_read import shape
from scripts.flexed_v8_live_slots import controls,study
from test_flexed_v8_paired import GOALS
from test_flexed_v8_scalar_loop import pairs,history


def context():
    settings=controls(study(83))
    schema=settings["inspection"]
    p=Plan(("S1","S2","S3","S4"),("D4","D3","D2","D1"),True,False,
           True,True,True,False,(),"sim",gated=True,follow_implicit=True)
    o=dict(settings["policy"],second_visit=True,observation_reduction=True,scalar_camera=True,
           scalar_shapes=(shape(schema,schema.second),),paired_follow_window=True)
    return p,schema,o,Window("D4",665.,205.,13,True)


class Retention(TestCase):
    def test_no_release_disappears_and_remote_requires_another_obligation(self):
        p,_,_,_=context()
        for old in p.follow:
            for target in set(p.follow)-{old}:
                for t in product((0,1),repeat=4):
                    pending=tuple(k for k,b in zip(p.follow,t) if b)
                    for usable in (False,True):
                        result,reuse=step.continuation(pending,old,target,retain=usable)
                        self.assertCountEqual(result,pending)
                        self.assertEqual(reuse,usable and old in pending and len(pending)>1)
                        if reuse:
                            self.assertEqual(result[1],old)
                        if target in pending:
                            self.assertEqual(result[0],target)
        with self.assertRaises(ValueError):
            step.continuation(("D1","D1"),"D4","D3")

    def test_exact_eligibility_at_the_second_stop(self):
        p,s,o,f=context()
        def sites(a=p,b=f,permissions=("D3","D1"),stored=("D4",),facts=None,**kw):
            return step.opportunity(a,b,facts or {},False,s,dict(o,**kw),permissions,stored)
        self.assertEqual(sites(),("D3","D1"))
        for x in (sites(permissions=()),sites(stored=()),sites(b=replace(f,pending=False)),
                  sites(a=replace(p,collective=True)),sites(a=replace(p,advance=False)),
                  sites(a=replace(p,combine_follow=True)),sites(a=replace(p,follow_implicit=False)),
                  sites(a=replace(p,gated=False)),sites(facts={"S1":False}),sites(disable_defer=True),
                  sites(disable_material=True),sites(typed_guards=False),sites(disable_second_leg=True)):
            self.assertFalse(x)
        self.assertFalse(sites(typed_camera=False))
        self.assertFalse(sites(independent_follow=False))

    def test_match_the_live_instrument_and_which_roles_pay_for_the_window(self):
        _,s,o,f=context()
        sig=shape(s,s.second)
        bank=pairs(n=76)
        costs=NS(prior=dict(camera_shapes={s.second:sig},
                        detail_pairs=bank+[dict(row,shape="foreign") for row in pairs(each=21.)]))
        self.assertTrue(step.service_known(s,o,costs))
        self.assertFalse(step.service_known(s,dict(o,typed_camera=False),costs))
        cal=NS(schema=s,options=o,costs=costs,surfaces={})
        self.assertEqual(step.follow_clocks(cal),(5.,2.,2.))
        bank[1]["field"]="foreign"
        self.assertFalse(step.service_known(s,o,costs))
        r=NS(ledger=NS(schema=s),inspection=s,typed_camera=True,dual_reader=True,
             scalar_camera=True,scalar_shapes=(sig,),timing_scope=NS(
                independent_follow=True,defer=True,parallel=True))
        self.assertTrue(step.active_camera(r,sig))
        r.timing_scope.independent_follow=False
        self.assertFalse(step.active_camera(r,sig))
        r.timing_scope.independent_follow=True
        r.typed_camera=False
        self.assertFalse(step.active_camera(r,sig))

    def test_both_the_stored_route_and_expiry_route_fit(self):
        p,_,o,f=context()
        g=stations("warehouse",4)
        g.update(H=GOALS["H"])
        def certified(q):
            return step.prove(p,q,NS(goals=g),o,"D3",False,perf_counter()+1.,{})
        verdict=certified(f)
        self.assertTrue(verdict["ok"])
        self.assertGreater(verdict["cached_paths"],0)
        self.assertGreaterEqual(verdict["seconds"],max(verdict["reacquire_s"],verdict["retained_s"]))
        for change in (dict(sends=verdict["sends"]-1),dict(seconds=verdict["seconds"]-.01),
                       dict(motion=verdict["motion"]-.01)):
            self.assertFalse(certified(replace(f,**change))["ok"])

    def test_a_late_response_can_change_the_proposal_but_cannot_grant_a_read(self):
        p,s,o,f=context()
        clocks=pairs(n=76)
        sig=shape(s,s.second)
        self.assertEqual(clocks[0]["shape"],sig)
        h=history()
        g=stations("warehouse",4)
        g.update(H=GOALS["H"])
        slow=[dict(block=str(i),status="complete",duration=11.,write_s=1.,n=4,
                   field=s.first,rank=0,outcome=[4,4,2,4]) for i in range(6)]
        fast=[dict(block="a"+str(i),status="complete",duration=3.8,write_s=1.,n=4,
                   field=s.first,rank=0,outcome=[4,4,4,2]) for i in range(30)]
        services=[dict(block=str(i),field=s.second,n=1,status="complete",shape=sig,outcome=[True],
                       duration=5.,write_s=3.) for i in range(4)]
        def quote(age,obs,cam):
            bank=dict(detail=cam,series=[],services=services)
            prior=calibration(dict(h,two_views=obs),bank,s,o)
            return step.quote(p,f,s,Costs(g,prior),o,False,age,("D3",),perf_counter()+1.)
        self.assertEqual(quote(1.,fast+slow,clocks)["selected"],"W")
        q=quote(3.4,fast+slow,clocks)
        self.assertEqual(q["target"],"D3")
        self.assertEqual(q["blocks"],6)
        self.assertEqual(q["max_remaining_s"],2.)
        self.assertEqual(quote(3.4,fast+slow,clocks[:3])["why"],"unmatched-stored-read")
        self.assertEqual(quote(3.4,fast+slow[:3],clocks)["selected"],"W")
        self.assertEqual(quote(10.,fast+slow,clocks)["selected"],"W")
        self.assertFalse("records" in q)


@skipUnless(Path("outputs/flexed-v8/camera-contract-01/paired-history.json").exists(),"private traces")
class ReceiptChain(TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.flexed_v8_second_control import setup
        cls.parameters,cls.boundaries=setup()

    def case(self,m,when="ordinary",bad=False):
        from scripts.flexed_v8_second_control import trial,Camera
        return trial(self.parameters,self.boundaries,m,when,Camera,"first-legal",invalidate=bad)

    def test_physical_receipt_and_report_use_the_original_token(self):
        for clock in ("ordinary","group-tail"):
            for m,here in (("0011","D3"),("0101","D2"),("1001","D1")):
                r=self.case(m,clock)
                self.assertEqual(r["remote"],1)
                self.assertEqual(r["read_at"],here)
                self.assertEqual(r["legs"].count("D4"),1)
                self.assertEqual(r["extra_shutter"],clock=="group-tail")
                b=self.case(m,clock,True)
                self.assertEqual(b["remote"],0)
                self.assertEqual(b["legs"].count("D4"),2)

    def test_rejected_arrival_does_not_become_a_current_image(self):
        a=self.case("0001")
        self.assertEqual(a["legs"][-3:],["D3","D4","H"])
        self.assertFalse(a["remote"])
        self.assertEqual(a["shots"],7)
        b=self.case("0000")
        self.assertFalse(b["remote"])
        self.assertEqual(b["shots"],6)
        self.assertEqual(b["calls"],2)
