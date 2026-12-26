"""Do not use future signs, missing photographs or an assumed spare call."""
from csv import DictReader
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.paired_choice import Window
from research.flexed_v8.receipt_swap import order_released
from research.flexed_v8.material_execution import MaterialWork
from scripts.flexed_v8_material_protocol import (controls, trial, RELEASE_GROUPS,
                                                   RELEASE_SOURCES, ARM)
from test_flexed_v8_paired import P,GOALS,SITES,SIDES,supported


class ReleaseOrder(TestCase):
    def setUp(self):
        self.schema=controls(trial(67))["inspection"]
        self.opt=controls(trial(67))["policy"]
        self.frame=Window("S4",640.,198.,9)
        self.plan=replace(P,collective=True,gated=True,follow_implicit=True,filters=())
        self.ready=("D1","D3","D4")
        self.known=dict(S1=True,S2=False,S3=True,S4=True)
        history=[dict(r,write_s=1.,field=self.schema.name("D4")) for r in supported()]
        pos=dict(H=0,S4=4,D1=1,D2=2,D3=3,D4=4)
        self.costs=SimpleNamespace(goals=GOALS,shots=[.3],prior=dict(two_views=history),
                                   travel=lambda a,b:1.+3.*abs(pos[a]-pos[b]))

    def quote(self,**kw):
        args=dict(plan=self.plan,facts=self.known,later=False,frame=self.frame,
                  schema=self.schema,costs=self.costs,opt=self.opt,ready=self.ready,until=float("inf"))
        args.update(kw)
        return order_released(**args)

    def test_independent_order_without_overlapped_travel(self):
        opt=dict(self.opt,disable_forward=True,independent_serial_order=True)
        result=self.quote(opt=opt)
        self.assertEqual(result["order"],self.ready[::-1])
        self.assertEqual(result["selected"],"reorder")
        self.assertEqual(result["debited_s"],0.)
        self.assertEqual(self.quote(opt=dict(opt,disable_defer=True))["selected"],"hold-order")
        self.assertEqual(self.quote(opt=dict(opt,schedule_released=False))["selected"],"hold-order")
        self.assertEqual(self.quote(opt=opt,ready=())["selected"],"hold-order")

    def test_only_a_real_receipt_and_unordered_permission(self):
        out=self.quote()
        self.assertEqual(out["selected"],"reorder")
        self.assertEqual(out["order"],self.ready[::-1])
        self.assertEqual(out["candidates"],5)
        self.assertEqual(out["risk_delta"],0.)
        self.assertTrue(out["reference"]["ok"] and out["proof"]["ok"])
        self.assertGreater(out["debited_s"],0.)
        self.assertGreater(out["gain_s"],self.opt["margin"])
        self.assertEqual(self.plan.follow,SIDES)
        cases=[dict(facts={k:v for k,v in self.known.items() if k!="S4"}),
               dict(facts=dict(self.known,S1=None)),dict(ready=self.ready[:2]),
               dict(ready=self.ready+("D2",)),dict(ready=("D1","D1","D4")),
               dict(frame=replace(self.frame,pending=True)),dict(frame=replace(self.frame,sends=4)),
               dict(frame=replace(self.frame,motion=15.)),dict(frame=replace(self.frame,seconds=50.)),
               dict(plan=replace(self.plan,follow_implicit=False)),
               dict(plan=replace(self.plan,combine_follow=True)),
               dict(plan=replace(self.plan,delay=False)),
               dict(plan=replace(self.plan,collective=False,immediate_follow="D1")),
               dict(plan=replace(self.plan,named=True)),dict(until=0.)]
        for k in ("disable_defer","disable_experience","disable_forward"):
            cases.append(dict(opt=dict(self.opt,**{k:True})))
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(self.quote(**case)["selected"],"hold-order")

    def test_time_support_and_failure_mass(self):
        self.costs.travel=lambda a,b:2.
        self.assertEqual(self.quote()["why"],"preserve")
        self.costs.travel=lambda a,b:25. if (a,b)==("S4","D1") else 2.
        self.assertEqual(self.quote()["selected"],"reorder")
        h=self.costs.prior["two_views"]
        h.extend(dict(h[0],block="miss%d"%i,status="failed",outcome=[]) for i in range(20))
        self.assertEqual(self.quote()["selected"],"hold-order")
        h.clear()
        self.assertEqual(self.quote()["why"],"unpriced-or-clipped")

    def test_actual_action_must_survive_revalidation(self):
        logs=[]
        book=SimpleNamespace(schema=self.schema,epoch="v",conflict=False,violations=False,
                            facts=self.known,outstanding=[SimpleNamespace(name=k) for k in self.ready],
                            permits=lambda k:k in self.ready)
        robot=SimpleNamespace(epoch="v",fresh=lambda:True,active=lambda:"S4",costs=self.costs,
                              log=lambda kind,**x:logs.append(x),single_leg=lambda k:True,
                              scene={"catalog":{"scene_conditions":{"dynamic":False}}},
                              may_capture=book.permits,timing_scope=SimpleNamespace(
                              parallel=True,defer=True,applies=lambda task,r:task=="user"))
        loop=SimpleNamespace(robot=robot,ledger=book,method="flexed",options=self.opt,held=None,step=5)
        work=MaterialWork(loop)
        work.plan=self.plan
        work.frame=lambda:self.frame
        work.reprice_released("D1","user")
        work.reprice_released(None,"other")
        loop.held=("occupied",)
        work.reprice_released(None,"user")
        loop.held=None
        work.saved=("occupied",)
        work.reprice_released(None,"user")
        work.saved=None
        self.assertFalse(logs)
        for m in ("original","typefly","srdrone"):
            loop.method=m
            work.reprice_released(None,"user")
        self.assertFalse(logs)
        loop.method="flexed"
        robot.single_leg=lambda k:False
        work.reprice_released(None,"user")
        self.assertEqual(logs[-1]["selected"],"hold-order")
        self.assertEqual(work.plan,self.plan)
        robot.single_leg=lambda k:True
        for change in (replace(self.frame,sends=5),replace(self.frame,motion=70.)):
            with patch.object(work,"frame",side_effect=(self.frame,change)):
                work.reprice_released(None,"user")
            self.assertEqual(logs[-1]["selected"],"hold-order")
        work.reprice_released(None,"user")
        self.assertEqual(logs[-1]["selected"],"reorder")
        self.assertEqual(work.plan.next(self.known),("D4",))
        self.assertEqual(set(work.plan.follow),set(self.plan.follow))
        self.assertEqual(work.plan.next(dict(self.known,D4=True)),("D3",))
        self.assertEqual(work.plan.next(dict(self.known,D4=True,D3=True)),("D1",))
        self.assertEqual(work.plan.next(dict(self.known,D4=True,D3=True,D1=True)),())

    def test_matching_clocks_and_authority(self):
        for n,src in zip(RELEASE_GROUPS,RELEASE_SOURCES):
            a,b=trial(n),trial(src)
            self.assertEqual(a["seed"],610840+n)
            self.assertEqual(controls(a)["timing_scope"],controls(b)["timing_scope"])
            self.assertEqual({k:v for k,v in controls(a)["policy"].items() if k!="schedule_released"},
                             controls(b)["policy"])
            self.assertEqual(a["forecast_sha256"],b["forecast_sha256"])
            self.assertEqual(set(a["order"]),set(ARM))
        for i in range(4):
            self.assertEqual({trial(n)["order"][i] for n in RELEASE_GROUPS},set(ARM))

    def test_entire_control_matrix(self):
        with Path("docs/FLEXED_V8_RELEASE_CONTROL.csv").open(newline="") as f:
            rows=list(DictReader(f))
        expected={(n,b,t,u) for n,b,(t,u) in product(range(62,66),range(16),
                         ((3.4,.95),(5.6,1.55),(9.25,2.3),(5.,5.))) if n!=65 or b}
        self.assertEqual(len(rows),len(expected))
        self.assertEqual(expected,{(int(r["group"]),int(r["pattern"],2),
                                 float(r["service_s"]),float(r["upload_s"])) for r in rows})
        for r in rows:
            self.assertAlmostEqual(float(r["old_s"])-float(r["new_s"]),float(r["saved_s"]),5)
            self.assertEqual(sorted(r["old_route"].split()),sorted(r["new_route"].split()))
            self.assertEqual(int(r["calls"]),5+r["pattern"].count("1"))
            self.assertEqual(r["old_shots"],r["new_shots"])
            self.assertEqual(r["old_wait"],r["new_wait"])
            if int(r["changed"])>0:
                self.assertGreater(float(r["quoted_s"]),.25)
                self.assertNotEqual(r["old_route"],r["new_route"])
