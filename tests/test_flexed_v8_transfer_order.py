"""Independent tests of the survey barrier, real release and local read terms."""
from csv import DictReader
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from research.flexed_v8.conditional_choice import reserve
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.paired_choice import Window
from research.flexed_v8.receipt_swap import alternate_reserve,order_released
from research.flexed_v8.material_execution import MaterialWork
from scripts.flexed_v8_material_protocol import (TRANSFER_SOURCES,TRANSFER_GROUPS,
                                                 controls,trial,ARM)
from test_flexed_v8_paired import GOALS,P,supported


class ConditionalReserve(TestCase):
    def setUp(self):
        self.cfg=controls(trial(70))
        self.opt=self.cfg["policy"]
        self.spec=self.cfg["inspection"]
        self.plan=replace(P,order=("S2","S1","S3","S4"),follow=("D2","D1","D3","D4"),
                          collective=True,gated=True,follow_implicit=True,filters=())
        self.frame=Window("S2",706.6,230.,13)

    def alternative(self,plan=None,frame=None,until=float("inf"),**opts):
        return alternate_reserve(plan or self.plan,frame or self.frame,GOALS,
                                 dict(self.opt,**opts),until=until)

    def test_single_causal_order_every_tie(self):
        p=self.plan
        routes={p.route({},x,False) for x in p.active_bits({})}
        self.assertFalse(reserve(routes,self.frame,GOALS,self.opt)["ok"])
        result=self.alternative()
        self.assertEqual(result["branches"],15)
        self.assertEqual((result["admissible"],result["considered"]),(3,23))
        self.assertTrue(result["proof"]["ok"])
        alt=replace(p,follow=result["order"])
        for bits in p.active_bits({}):
            a,b=p.route({},bits,False),alt.route({},bits,False)
            self.assertEqual(a[:4],b[:4])
            self.assertEqual(sorted(a),sorted(b))
        for f in (replace(self.frame,seconds=400.),replace(self.frame,motion=30.),
                  replace(self.frame,sends=9),replace(self.frame,pending=True)):
            self.assertIsNone(self.alternative(frame=f))
        for k in ("follow_implicit","collective","finish","delay"):
            self.assertIsNone(self.alternative(plan=replace(p,**{k:False})))
        self.assertIsNone(self.alternative(plan=replace(p,combine_follow=True)))
        self.assertIsNone(self.alternative(until=0.))
        self.assertIsNone(self.alternative(disable_defer=True))

    def test_ordinary_fallback_on_change(self):
        records=[]
        ledger=Ledger(self.plan.order,self.plan.epoch,schema=self.spec)
        robot=SimpleNamespace(epoch=self.plan.epoch,flight=SimpleNamespace(goals=GOALS),fresh=lambda:True,
                 scene={"catalog":{"scene_conditions":{"dynamic":False}}},timing_scope=self.cfg["timing_scope"],
                 log=lambda kind,**k:records.append((kind,k)))
        wrapper=MaterialWork(SimpleNamespace(options=self.opt,method="flexed",ledger=ledger,robot=robot,held=None))
        wrapper.plan=self.plan
        with patch.object(wrapper,"frame",return_value=replace(self.frame,sends=9)):
            self.assertFalse(wrapper.check(self.frame,2))
        self.assertEqual(wrapper.plan,self.plan)
        with patch.object(wrapper,"frame",return_value=self.frame):
            self.assertTrue(wrapper.check(self.frame,2))
        self.assertEqual(wrapper.plan.order,self.plan.order)
        self.assertNotEqual(wrapper.plan.follow,self.plan.follow)
        self.assertEqual(sum(kind=="certified-alternative" for kind,_ in records),1)
        self.assertFalse(ledger.facts)
        self.assertFalse(any(ledger.permits(k) for k in wrapper.plan.follow))

    def test_project_a_job_without_launching_or_inventing_a_clock(self):
        known=dict(S1=False,S2=False,S3=True,S4=True)
        frame=replace(self.frame,at="S4")
        history=[dict(r,field=self.spec.second,write_s=1.) for r in supported()]
        costs=SimpleNamespace(goals=GOALS,shots=[.2],prior=dict(two_views=history),
                travel=lambda a,b:5. if (a,b)==("S4","D3") else 3.)
        def quote(**kw):
            return order_released(self.plan,known,False,frame,self.spec,costs,dict(self.opt,**kw),
                                  ready=("D3","D4"),until=float("inf"))
        self.assertEqual(quote(forecast_released=False)["selected"],"hold-order")
        q=quote()
        self.assertEqual(q["selected"],"reorder")
        self.assertLess(q["without_credit_s"],0.)
        self.assertEqual(q["projected"]["origin"],q["order"][0])
        self.assertEqual(q["projected"]["target"],q["order"][1])
        self.assertLessEqual(q["credit_s"],q["debited_s"])
        self.assertEqual(known,dict(S1=False,S2=False,S3=True,S4=True))
        for row in history:
            row["write_s"]=None
        self.assertEqual(quote()["selected"],"hold-order")
        self.assertEqual(quote()["credit_s"],0.)

    def test_protocol_and_local_query(self):
        for n,src in zip(TRANSFER_GROUPS,TRANSFER_SOURCES):
            cfg=trial(n)
            self.assertEqual(cfg["seed"],610840+n)
            self.assertEqual(cfg["transfer"],trial(src)["transfer"])
            self.assertEqual(cfg["model"],"gpt-6.1-terra")
            self.assertEqual(cfg["effort"],"medium")
            self.assertEqual(cfg["per_arm"],14)
            self.assertTrue(controls(cfg)["policy"]["certify_implicit"])
            if controls(cfg)["inspection"].collective:
                wording=controls(cfg)["inspection"].branch()
                self.assertIn("iv 是本地查询",wording)
                self.assertIn("p 会将照片送去判读",wording)
        for i in range(4):
            self.assertEqual({trial(n)["order"][i] for n in TRANSFER_GROUPS},set(ARM))

    def test_no_coverage_loss_from_new_prices(self):
        with Path("docs/FLEXED_V8_RELEASE_STARTS.csv").open(newline="") as f:
            rows=list(DictReader(f))
        self.assertEqual(len(rows),240)
        self.assertEqual(len({(r["origin"],r["seconds"],r["pattern"]) for r in rows}),240)
        for r in rows:
            self.assertEqual(sorted(r["prior_route"].split()),sorted(r["new_route"].split()))
            self.assertEqual(sorted(r["fixed_route"].split()),sorted(r["new_route"].split()))
            self.assertLessEqual(int(r["redeemed"]),int(r["proven"]))
            self.assertLessEqual(int(r["proven"]),int(r["projections"]))
            if r["seconds"]==r["upload"]:
                self.assertEqual(r["redeemed"],"0")
        self.assertEqual(sum(int(r["found_route"]) for r in rows),120)
