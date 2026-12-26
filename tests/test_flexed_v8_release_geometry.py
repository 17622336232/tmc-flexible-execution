"""Past movement cannot grant an observation or make an unresolved site negative."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from research.flexed_v8.paired_choice import Window
from research.flexed_v8.receipt_swap import order_released
from scripts.flexed_v8_field_protocol import controls,study
from test_flexed_v8_paired import P,GOALS,supported


class Origin(TestCase):
    def setUp(self):
        c=controls(study(83))
        self.schema=c["inspection"]
        self.opt=dict(c["policy"],release_geometry=True)
        self.frame=Window("D4",600.,215.,10)
        self.plan=replace(P,batch=True,gated=True,follow_implicit=True,combine_follow=True,filters=())
        self.facts=dict(S1=True,S2=True,S3=True,S4=False)
        self.due=("D1","D2","D3")
        pos=dict(D1=1,D2=2,D3=3,D4=4,S4=4,H=0)
        history=[dict(r,write_s=1.,field=self.schema.second) for r in supported()]
        self.costs=SimpleNamespace(goals=GOALS,shots=[.3],prior=dict(two_views=history),
                 travel=lambda a,b:0. if a==b else 1.+4.*abs(pos[a]-pos[b]))

    def quote(self,**changes):
        fields=dict(plan=self.plan,facts=self.facts,later=False,frame=self.frame,schema=self.schema,
                    costs=self.costs,opt=self.opt,ready=self.due,retired="D4",until=float("inf"))
        fields.update(changes)
        return order_released(**fields)

    def test_adverse_return_changes_the_pose_not_the_service(self):
        a=self.quote()
        self.assertEqual(a["order"],self.due[::-1])
        self.assertEqual(a["question_order"],self.due)
        self.assertEqual(a["service_credit_s"],0.)
        self.assertTrue(a["reference"]["ok"] and a["proof"]["ok"])
        self.assertEqual(a["retired"],"D4")
        self.assertEqual(self.quote(plan=replace(self.plan,combine_follow=False))["selected"],"reorder")
        for overrides in (dict(facts=dict(self.facts,S4=None)),dict(facts=dict(self.facts,S4=True)),
                          dict(ready=self.due+("D4",)),dict(held=True),dict(retired="D3"),
                          dict(frame=replace(self.frame,sends=0)),dict(frame=replace(self.frame,pending=True)),
                          dict(frame=replace(self.frame,motion=1.)),dict(frame=replace(self.frame,seconds=1.)),
                          dict(until=0.),dict(plan=replace(self.plan,follow_implicit=False)),
                          dict(plan=replace(self.plan,named=True)),dict(retired=None)):
            self.assertEqual(self.quote(**overrides)["selected"],"hold-order",overrides)
        for key in ("disable_experience","disable_defer"):
            self.assertEqual(self.quote(opt=dict(self.opt,**{key:True}))["selected"],"hold-order")

    def test_early_arrival_stays_first_and_uses_same_photo(self):
        due=("D4","D1","D2","D3")
        a=self.quote(plan=replace(self.plan,follow=due),facts=dict(self.facts,S4=True),ready=due,
                     retired=None,arrived="D4",held=True)
        self.assertEqual(a["order"],("D4","D3","D2","D1"))
        self.assertEqual(a["question_order"],due)
        self.assertTrue(a["shutter_paid"])

    def test_no_advance_ablation_still_prices_released_order(self):
        a=self.quote(frame=replace(self.frame,at="S4"),retired=None,
                     opt=dict(self.opt,disable_forward=True,disable_material=True))
        self.assertEqual(a["selected"],"reorder")
        self.assertEqual(a["debited_s"],0.)
        a=self.quote(opt=dict(self.opt,release_geometry=False))
        self.assertEqual(a["selected"],"hold-order")
