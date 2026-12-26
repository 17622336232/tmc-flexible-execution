"""Advisory widths never add task rights or fabricate a controller approval."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase,skipUnless
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.conditional_choice import local_order,Prefix
from research.flexed_v8.task_constraints import relation_prompt,bind_relation
from research.flexed_v8.referee import lines
from scripts.flexed_v8_first_choice import GROUPS,CLOSE,inputs,decision,context,confirmed
from test_flexed_v8_relation import ORIGINAL,Camera,make
from test_flexed_v8_paired import P,SIDES


def offer(goal):
    return dict(work=dict(coverage="all",detail_if=dict(field="box_count",op="lt",value=3),
                          on_read="each",on_follow="together",finish="H"),
                action=dict(type="move",goal=goal))


class Initial(TestCase):
    def test_change_only_the_description_not_the_grant(self):
        with TemporaryDirectory() as tmp:
            cfg,settings,r=make(Path(tmp),39)
            new=relation_prompt(r.inspection,ORIGINAL,typed=True,constrained=True,width_preference=True)
            self.assertIn('"on_read":"首批方式"',new)
            self.assertIn('"on_follow":"复查方式"',new)
            self.assertIn('"work":null',new)
            self.assertNotIn('"on_read":"each"',new)
            self.assertNotIn('"on_read":"together"',new)
            with self.assertRaises(ValueError):
                relation_prompt(r.inspection,ORIGINAL,width_preference=True)
            def check(x):
                return bind_relation(r,x,cfg["instruction"],typed=True,width_preference=True)
            v=offer("S1")
            backup=deepcopy(v)
            plan,delay=check(v)
            self.assertEqual(v,backup)
            self.assertTrue(delay)
            self.assertTrue(plan.combine_follow)
            self.assertEqual(plan.next(dict(S1=True),delay),("S2",))
            self.assertEqual(plan.next(dict(S1=True,S2=False,S3=True,S4=False),delay),("D1","D3"))
            self.assertIsNone(check(dict(v,work=None)))
            self.assertIsNone(check(dict(v,work=dict(v["work"],on_follow="cancel"))))
            r.timing_scope=replace(r.timing_scope,combine=False)
            self.assertIsNone(check(v))
            r.timing_scope=replace(r.timing_scope,combine=True,defer=False)
            self.assertIsNone(check(v))

    def test_late_grant_preserves_the_immediate_next_move(self):
        class Late(Camera):
            def request(self,prompt,data,images):
                if self.calls==0:
                    self.calls+=1
                    return dict(action=dict(type="move",goal="S1"))
                if self.calls==1:
                    self.calls+=1
                    first=dict(object_id="S1",facts=dict(box_count=self.bits[0]),
                               evidence_image_id=data["current_image_id"])
                    return dict(offer(self.next_move),records=[first])
                self.jobs.append(tuple(q["view"] for q in data["question_photos"]))
                return super().request(prompt,data,images)
        for first,next_move in ((3,"S2"),(2,"D1")):
            with TemporaryDirectory() as tmp:
                root=Path(tmp)
                cfg,settings,r=make(root,39)
                settings["policy"].update(relation_binding=True,typed_guards=True,
                                  separate_outstanding=True,width_preference=True)
                actor=Late("flexed",r.inspection,[first,2,2,4])
                actor.root,actor.n,actor.next_move=root,39,next_move
                actor.damage=None
                actor.jobs=[]
                with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM=ORIGINAL)):
                    result,_=control.run(r,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                        model=actor,trace=Timeline(root/"timeline.jsonl"),method="flexed",
                        settings=settings,started=monotonic())
                self.assertEqual(result["outcome"],"accepted")
                self.assertEqual(actor.jobs[0],(next_move,))
                log=lines(root/"scheduler.jsonl")
                self.assertEqual([r["status"] for r in log if r["event"]=="relation-response"],
                                 ["omitted","confirmed"])
                self.assertEqual(r.active(),"H")
                if first==3:
                    self.assertEqual(actor.jobs,[("S2",),("S3",),("S4",),("D2","D3")])
                else:
                    self.assertEqual(actor.jobs.count(("D1",)),1)

    def test_order_needs_independent_support(self):
        p=replace(P,batch=True,combine_follow=True)
        action=Prefix("P",("D4",),False)
        before=local_order(p,p.order,action,{})
        self.assertEqual(before.follow,SIDES)
        opened=replace(p,follow_implicit=True)
        self.assertEqual(local_order(opened,p.order,action,{}).follow[0],"D4")
        self.assertEqual(local_order(opened,p.order,action,{"disable_defer":True}),opened)

    def test_filter_for_one_new_proposed_sweep_is_not_success(self):
        items=[dict(group=n,valid_start=True,delegated=True,fallback=False,explicit=True,
                    typed_fields_complete=True,read="each",proposed=1) for n in GROUPS]
        self.assertFalse(decision(items)["eligible_for_simulation"])
        items[1].update(read="together",proposed=4)
        self.assertTrue(decision(items)["eligible_for_simulation"])
        items[1].update(typed_fields_complete=False)
        self.assertFalse(decision(items)["eligible_for_simulation"])
        with self.assertRaises(ValueError):
            decision(items[:-1])

    @skipUnless(CLOSE.is_file(),"Private initial photo binding")
    def test_seven_intact_actual_controller_inputs(self):
        for n in GROUPS:
            job,_=inputs(n)
            row,_=confirmed(n)
            self.assertEqual(job["data"],row["input"])
            self.assertEqual(job["picture"],row["image_sha256"][0])
            pro=deepcopy(row["output"])
            pro["work"].update(on_read="each",on_follow="together")
            self.assertTrue(context(n,row,changed=True,reply=pro)["explicit"])
            if n==86:
                pro["work"]["keep_if"]={"possible":True}
                self.assertFalse(context(n,row,changed=True,reply=pro)["typed_fields_complete"])
