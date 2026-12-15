"""Separate task identity, physical coverage, controller prices and authorization."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.decision_clocks import adjust,support,cost
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Costs,State
from research.flexed_v8.survey_completion import whole
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile_referee import survey_reference,survey_entry
from scripts.flexed_v8_decision_clocks import compare
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_survey_scope import CONFIGS,example,observation,history,trial,SITES,MAP,field


def clocks(one=7.,four=10.):
    return dict(blocks=[dict(block=i,series=[[one]*4],startup_failed=1,after_entry_failed=False)
                        for i in range(4)],
                paired=[dict(block=i,valid=True,seconds=four) for i in range(2)])


class Roles(TestCase):
    def setUp(self):
        self.cfg=CONFIGS[4]
        self.opt=dict(self.cfg["policy"],single_pass_camera=True)
        self.state=State(SITES,{},"S1",0.,680.,13,3,225.,verified_finish=True,collective_tails=((),))
        self.grant=Intention(order=SITES,on_survey=True,on_finish=True)
        self.h=dict(history(2.),decision_clocks=clocks())
        self.costs=Costs(dict(stations("warehouse",4),H=MAP["H"]),self.h)
        self.costs.front_duration=lambda *args:3.7
        self.costs.shots=[.3]

    def evaluate(self,state=None,grant=None):
        s=state or self.state
        d=whole(s,self.costs,self.opt,grant or self.grant,"flexed")
        return adjust(d,s,self.costs,self.opt)

    def test_preserve_last_wait_and_never_override_a_veto(self):
        self.assertEqual(cost((2.,2.,2.,7.),[4.]*3),19.)
        q=self.evaluate()
        self.assertEqual(q["before_role_adjustment"]["selected"],"single")
        self.assertEqual(q["selected"],"combine")
        self.assertAlmostEqual(q["gain_s"],5.06)
        no=replace(self.grant,on_finish=False)
        self.assertEqual(self.evaluate(grant=no)["selected"],"single")
        self.assertEqual(self.evaluate(grant=replace(self.grant,on_survey=False))["selected"],"single")
        self.assertEqual(self.evaluate(state=replace(self.state,sends=1))["selected"],"single")
        self.h["decision_clocks"]=clocks(four=18.)
        self.assertEqual(self.evaluate()["selected"],"single")

    def test_failures_are_not_dropped(self):
        for name in ("failed","invalid","duplicate","short","fewer","extra","zero"):
            a=clocks()
            if name=="failed":
                a["blocks"][-1]["after_entry_failed"]=True
            if name=="duplicate":
                a["blocks"][2]["block"]=1
            if name=="invalid":
                a["paired"][0]["valid"]=False
            if name=="short":
                a["blocks"][0]["series"][0].pop()
            if name=="fewer":
                a["blocks"].pop()
            if name=="extra":
                a["labels"]=[]
            if name=="zero":
                a["blocks"][0]["series"][0][0]=0.
            with self.subTest(case=name):
                self.assertFalse(support(a,4,48.))
                self.h["decision_clocks"]=a
                self.assertEqual(self.evaluate()["selected"],"single")

    def test_out_of_layout_prices_ignore_own_durations(self):
        a=clocks()["blocks"]
        b=deepcopy(a)
        b[0]["series"][0]=[40.]*4
        cal=[dict(single=5.,valid=True,usable=True)]*4
        self.assertEqual(compare(a,cal)["rows"][0]["predicted_s"],compare(b,cal)["rows"][0]["predicted_s"])

    def test_new_and_previous_clocks_in_same_exec_loop(self):
        slow=self.h
        now,trace=trial(self.cfg,"flexed",profile=slow)
        self.assertEqual(now,[4])
        self.assertTrue(any(r.get("why")=="supported-decision-clocks" for r in trace))
        previous,_=trial(self.cfg,"flexed",2.)
        self.assertEqual(previous,[1]*4)
        deferred,_=trial(self.cfg,"flexed",profile=slow,authorize=False)
        self.assertEqual(deferred,[1]*4)


class ReferenceBinding(TestCase):
    def test_use_the_user_value_and_physical_id(self):
        cfg=CONFIGS[4]
        schema=public_controls(cfg)["inspection"]
        rows=[dict(example(i),order_count=9) for i in range(1,5)]
        expected,instrument=survey_reference(cfg,rows)
        for i in range(1,5):
            r=observation(cfg,i)
            key="S"+str(i)
            obs=field(schema,key,r,"f")
            self.assertTrue(schema.fields(obs,SITES))
            self.assertEqual(survey_entry(obs,SITES,instrument,True)[1],expected[key])
            # Real instrument values take precedence over the hidden default.
            self.assertEqual(r["order_count"],cfg["transfer"]["provided_counts"][r["asset_id"]])
            self.assertNotEqual(r["order_count"],9)
            for qty in (None,True,9):
                wrong=field(schema,key,dict(r,order_count=qty),"f")
                self.assertFalse(schema.fields(wrong,SITES))
                judge=survey_entry(wrong,SITES,instrument,True)
                self.assertTrue(not judge or judge[1]!=expected[key])
        mismatch=deepcopy(cfg)
        mismatch["transfer"]["provided_counts"]["BAY-01"]=8
        with self.assertRaises(ValueError):
            public_controls(mismatch)
        with self.assertRaises(ValueError):
            survey_reference(mismatch,rows)
