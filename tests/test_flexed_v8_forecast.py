"""Scope, age and measured width controls, independent of simulator state."""
from types import SimpleNamespace
from unittest import TestCase

from research.flexed_v8.conditional_choice import support
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import Plan,Window,first_batch,follow_upper_windows
from scripts.flexed_v8_material_protocol import (
    ARM,FORECAST_GROUPS,FORECAST_SOURCES,controls,trial)
from scripts.flexed_v8_generalization import config,validate,path
from research.flexed_v8.referee import read
from test_flexed_v8_timing_protocol import GOALS,SITES,SIDES


class CostInstruments(TestCase):
    def test_layout_votes_once_and_then_survival_has_its_original_mass(self):
        cfg=trial(62)
        settings=controls(cfg)
        def row(block,seconds,value):
            return dict(field="box_count",n=1,status="complete",write_s=1.,
                        duration=float(seconds),block=block,outcome=[value])
        history=[row("a",6,1),row("a",2,2),row("b",7,3),row("c",4,4),row("d",7,1)]
        def empirical(age,record):
            batches,note=support(None,{},("S1",),"box_count",record,age,settings["policy"])
            return batches.get("empirical",[])
        self.assertEqual(sum(t.weight for t in empirical(0.,history)),4.)
        young=empirical(1.,history)
        self.assertEqual(len(young),4)
        self.assertEqual(sum(t.weight for t in young),3.5)
        self.assertEqual(next(t.weight for t in young if t.block=="a"),.5)
        self.assertEqual(sum(t.weight for t in empirical(1.,history+history)),3.5)
        self.assertFalse(empirical(3.,history))

    def test_timing_needs_matching_direction_and_layout_support(self):
        g=dict(S1=dict(x=0,y=0,z=0),D1=dict(x=1,y=0,z=0))
        def pool(n):
            return [dict(roles="SD",meters=1.,seconds=t,block=str(i)) for i,t in
                    enumerate([2.,4.,6.,8.][:n])]
        hist=dict(legs=[dict(returning=False,meters=1.,seconds=11.)],photos=[.3])
        short=pool(3)+pool(3)*7
        sparse=Costs(g,dict(hist,role_legs=short))
        self.assertEqual(sparse.travel("S1","D1"),11.)
        costs=Costs(g,dict(hist,role_legs=pool(4)+pool(1)*8))
        self.assertEqual(costs.travel("S1","D1"),5.)
        self.assertEqual(costs.travel("D1","S1"),11.)
        costs.update("S1","D1",9.)
        self.assertEqual(costs.travel("S1","D1"),6.)
        self.assertEqual(costs.front_duration("S1","D1",4),6.)

    def test_four_group_contract_original_thresholds(self):
        self.assertEqual(len(FORECAST_GROUPS),4)
        for n,m in zip(FORECAST_GROUPS,FORECAST_SOURCES):
            cfg=config(n)
            self.assertEqual(read(path(n)),cfg)
            self.assertEqual(validate(cfg),n)
            ref=trial(m)
            for k in ("instruction","policy","model","effort","deadline","per_arm","motion_budget","transfer"):
                self.assertEqual(cfg[k],ref[k])
            self.assertEqual(set(cfg["order"]),set(ARM))
            self.assertEqual(cfg["seed"],610840+n)
        for i in range(4):
            self.assertEqual({trial(n)["order"][i] for n in FORECAST_GROUPS},set(ARM))
        self.assertEqual(len({trial(n)["transfer"]["scene"] for n in FORECAST_GROUPS}),3)
        self.assertFalse(getattr(controls(config(65))["inspection"],"precollect",False))

    def test_secondary_overlap_never_exceeds_the_matched_window(self):
        # Four S departures can exploit only .5s each. Three subsequent D
        # departures have 4s of physical work but only 1s of usable history.
        plan=Plan(SITES,SIDES,False,False,True,True,True,False,(("blocked",False),),"current")
        tags=controls(config(60))
        frame=Window("S1",697.,235.,13)
        rows=[]
        series=[]
        for i in range(4):
            each=[4.7,4.9,5.1,5.3]
            s=dict(block=str(i),field="blocked",status="complete")
            rows.extend(dict(s,n=1,duration=t,write_s=t-.5,outcome=[False]) for t in each)
            rows.append(dict(s,n=4,duration=8.,write_s=1.,outcome=[False]*4))
            rows.append(dict(s,n=1,field="extinguisher_present",duration=2.,write_s=1.,outcome=[True]))
            envelope=dict(single=each,group=8.,matching=True,outcome=[False]*4)
            series.append(dict(block=str(i),field="blocked",incomplete=False,envelopes=[envelope]))
        clock=SimpleNamespace(goals=GOALS,shots=[1.],travel=lambda a,b:float(a!=b)*3.,
                              prior=dict(series=series,two_views=rows))
        def compare(enabled):
            return first_batch(plan,frame,tags["inspection"],clock,
                               dict(tags["policy"],match_follow_writes=enabled),tags["timing_scope"])
        old=compare(False)
        revised=compare(True)
        self.assertAlmostEqual(revised["scores"]["together"]["gain_s"]-
                               old["scores"]["together"]["gain_s"],9.)
        self.assertEqual((old["selected"],revised["selected"]),("each","together"))
        self.assertEqual(revised["matched_detail_caps"],4)
        self.assertTrue(revised["proof"]["ok"])
        rows.append(dict(rows[-1],write_s=None))
        self.assertEqual(follow_upper_windows(rows,plan,tags["inspection"])["3",1],float("inf"))
        self.assertEqual(compare(True)["unknown_detail_caps"],1)
        series[0]["envelopes"][0].update(group_status=["unresolved"],matching=False)
        self.assertFalse(compare(True)["changed"])
        self.assertEqual(compare(True)["why"],"increased-occupancy-or-failure-risk")
