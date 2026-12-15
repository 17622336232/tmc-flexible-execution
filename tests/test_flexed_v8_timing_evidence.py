"""Reproducible causal controls without transport, private images or raw answers."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.task_constraints import compile_plan
from research.flexed_v8.mobile import Costs
from research.flexed_v8.inspection import stations
from scripts.flexed_v8_same_photos import single_input
from scripts.flexed_v8_timing_report import PUBLIC,check_csv,verify,released_capacity
from scripts.flexed_v8_contingency import (Context,exhaustive,tabulate,simulate,proposal,
       fixed_next,Window,FRONTS,POLICIES,config)
from test_flexed_v8_timing_protocol import make,proposal as work
from test_flexed_v8_paired import supported,costs


def experiment(n):
    with TemporaryDirectory() as tmp:
        cfg,opt,r=make(Path(tmp),n)
        plan=compile_plan(r,work(r.inspection,"each" if n==36 else "together"),cfg["instruction"])
        history=[]
        for field,size in (("asset_id",1),("box_count",1),("box_count",4)):
            for row in supported():
                history.append(dict(row,field=field,n=size,outcome=[1]*size))
        goals=dict(stations("warehouse",4),H=dict(x=-6.,y=-3.,z=1.19,yaw=.74))
        clock={("asset_id",1):4.,("box_count",1):4.,("box_count",4):7.}
        return Context(plan,r.inspection,Costs(goals,costs(history)),opt["policy"],
                       r.timing_scope,clock,720.,240.,14,6.)


class Generalization(TestCase):
    def test_enumerated_coverage_and_ordinary_async(self):
        for n in (36,37):
            ctx=experiment(n)
            rows=exhaustive(ctx,1.)
            self.assertEqual(len(rows),16 if n==36 else 15)
            for row in rows:
                for run in row["runs"].values():
                    self.assertEqual(run["delivered"],4+row["bits"].count("1"))
                    self.assertTrue(run["order"].endswith(" H"))
                    for action in run["actions"]:
                        k=action["site"]
                        if k and k.startswith("D"):
                            self.assertIs(action["visible"]["S"+k[1:]],True)
                            if n==37:
                                self.assertTrue(set(FRONTS)<=set(action["visible"]))
            if n==37:
                self.assertEqual(tabulate(rows)["known_next"]["tied"],15)

    def test_permission_and_resource_ablation(self):
        ctx=experiment(36)
        frame=Window("S1",703.,231.,13,True)
        self.assertIsNone(fixed_next(ctx.plan,{},False))
        self.assertEqual(fixed_next(ctx.plan,{},True),"S2")
        for var in (replace(frame,seconds=2.),replace(frame,motion=1.),replace(frame,sends=2)):
            for mode in ("later","flexed"):
                self.assertIsNone(proposal(ctx,mode,ctx.plan,{},mode=="later",var)[0])
        for mode in POLICIES:
            fail=simulate(ctx,mode,(True,)*4,failed=3)
            self.assertFalse(fail["passed"])
            self.assertEqual((fail["calls"],fail["delivered"],fail["restricted_s"]),(3,0,720.))
            short=simulate(ctx,mode,(False,)*4,failed=6)
            self.assertTrue(short["passed"])

    def test_capacity_needs_the_previous_records_and_actual_direct_flight(self):
        def reading(k,v):
            return dict(object_id=k,facts=dict(box_count=v))
        def data(k,rows):
            return {"input":dict(question_photos=[dict(view=k)],records=rows,geometry=dict(station=k),
                         scene_conditions=dict(state_version="epoch",dynamic=False))}
        items=[reading(k,v) for k,v in zip(FRONTS,(3,3,2,1))]
        jobs=[(2.,6.,"model",1),(11.,15.,"model",2)]
        body=[(6.,9.,"move","D2"),(9.,10.,"photo","D2")]
        def compare(rows,steps=body):
            return released_capacity(config(37),[data("D1",rows),data("D2",items)],jobs,steps)
        self.assertEqual(compare(items),(4.,1))
        self.assertEqual(compare(items[:-1]),(0.,0))
        self.assertEqual(compare(items+[reading("S2",1)]),(0.,0))
        self.assertEqual(compare(items[:1]+[reading("S2",1)]+items[2:]),(0.,0))
        self.assertEqual(compare(items,[(6.,7.,"move","via-S2")]+body),(0.,0))

    def test_split_question_keeps_role_and_single_image(self):
        group=dict(question_photos=[dict(view=k,image_id="p"+k) for k in FRONTS],
                   recent_images=[dict(image_id="p"+k) for k in FRONTS[:-1]],current_image_id="pS4")
        for k in FRONTS:
            q=single_input(group,k)
            self.assertEqual(shown_ids(q),["p"+k])
            self.assertEqual("current_image_id" in q,k=="S4")
            self.assertEqual(len(q["question_photos"]),1)
        self.assertEqual(len(group["recent_images"]),3)

    def test_full_public_matrix_keeps_all_forecasts_including_failures(self):
        rows=check_csv(PUBLIC)
        self.assertEqual(len(rows),16)
        verify(rows)
        failed=next(r for r in rows if int(r["uncredited_launches"]))
        amended=[dict(r,launch_forecasts="") if r is failed else r for r in rows]
        with self.assertRaises(ValueError):
            verify(amended)
