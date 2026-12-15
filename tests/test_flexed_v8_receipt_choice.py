"""Check the controller boundary without relying on prior scene photographs."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.paired_choice import Window,decide,next_is_fixed
from research.flexed_v8.receipt_choice import reconsider
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_scope_control import scenario,resource_cut,map_control,validate_table,PUBLIC
from scripts.flexed_v8_contingency import config,simulate,FRONTS,POLICIES
from test_flexed_v8_timing_evidence import experiment
from test_flexed_v8_timing_protocol import clock,Flight,Synthetic


def make(reverse=False,parallel=True):
    v=scenario(experiment(36),22,False,reverse,parallel)
    v.policy=dict(v.policy,resolved_timing="adaptive",fixed_follow_clock=True)
    v.prices.prior["two_views"]=(clock("blocked",[True]*6)+clock("asset_id",[True]*6)
                                 +clock("extinguisher_present",[False]*2))
    v.clock={("blocked",1):4.,("blocked",4):6.,("extinguisher_present",1):5.}
    return v


class ConditionalPolicy(TestCase):
    def test_published_matrix_is_complete_and_identifies_common_effect(self):
        import csv
        with PUBLIC.open(encoding="utf8",newline="") as stream:
            rows=validate_table(list(csv.DictReader(stream)))
        self.assertEqual(len(rows),48)
        self.assertEqual(sum(int(r["count"]) for r in rows),768)
        with self.assertRaises(ValueError):
            validate_table(rows[1:])
        with self.assertRaises(ValueError):
            validate_table([dict(rows[0],both="700.5")]+rows[1:])

    def test_after_receipt_requires_a_real_due_source_and_complete_tour(self):
        frame=Window("S2",660.,210.,12)
        for reverse in (False,True):
            c=make(reverse)
            def check(current=frame,origin="S1",known=True,direct=True,defer=True):
                return reconsider(c.plan,{"S1":known},origin,current,c.prices,c.policy,
                                  direct=direct,defer=defer)
            yes=check()
            self.assertEqual(yes["selected"],"postpone" if reverse else "direct")
            self.assertEqual(yes["branches"],8)
            self.assertTrue(yes["proof"]["ok"])
            self.assertEqual(check(direct=False,defer=False)["selected"],"restore")
            self.assertEqual(check(defer=False)["selected"],"direct")
            self.assertEqual(check(known=False)["selected"],"restore")
            self.assertEqual(check(known=1)["selected"],"restore")
            self.assertEqual(check(origin="S3")["selected"],"restore")
            for k in (dict(seconds=5.),dict(sends=2),dict(at="D2"),dict(motion=1.),dict(pending=True)):
                self.assertEqual(check(replace(frame,**k))["selected"],"restore")

    def test_time_transfer_is_only_for_independent_already_required_work(self):
        c=make()
        at=Window("D1",660.,190.,11,True)
        known=dict(S1=True)
        self.assertEqual(next_is_fixed(c.plan,known,("D1",),False),"S2")
        self.assertIsNone(next_is_fixed(c.plan,{},("D1",),False))
        self.assertIsNone(next_is_fixed(c.plan,{},("S1",),False))
        def vote(info=known,age=0.,**params):
            return decide(c.plan,info,False,at,c.schema,c.prices,dict(c.policy,**params),age)
        self.assertEqual(vote(fixed_follow_clock=False)["why"],"no-history-support")
        yes=vote()
        short=decide(c.plan,known,False,replace(at,seconds=620.),c.schema,c.prices,c.policy,0.)
        self.assertEqual(short["why"],"no-joint-continuation")
        self.assertEqual(yes["fixed_successor"],"S2")
        self.assertEqual(yes["selected"],"move:S2")
        self.assertEqual(vote(age=6.)["selected"],"wait")
        for item in c.prices.prior["two_views"]:
            if item["field"]=="asset_id":
                item["outcome"]=["Not a release"]
        self.assertEqual(yes["scores"],vote()["scores"])
        c.prices.prior["two_views"]=clock("asset_id",[True]*6)
        self.assertEqual(vote()["why"],"no-history-support")
        denied=decide(c.plan,{},False,replace(at,at="S1"),c.schema,c.prices,c.policy,0.)
        self.assertEqual(denied["why"],"no-history-support")

    def test_map_denial_reinstates_the_entire_detour(self):
        rows=map_control(make())
        data={(v["block"],v["option"]):v for v in rows if v["policy"]=="flexed"}
        self.assertLess(data[False,"direct"]["charged"],data[False,None]["charged"])
        for option in ("direct","adaptive"):
            self.assertEqual(data[True,option]["charged"],data[True,None]["charged"])
            self.assertEqual(data[True,option]["movement"],data[True,None]["movement"])
            self.assertIn("restore",data[True,option]["actions"])

    def test_budget_interaction_and_global_motion_prohibition(self):
        ctx=make(parallel=False)
        check=next(q for q in resource_cut(ctx) if q["limit"]==7)
        self.assertTrue(check["isolated"])
        self.assertFalse(check["joint_slots"])
        self.assertEqual(check["overflow"],1)
        self.assertEqual(check["lacks_reserve"],11)
        for mode in POLICIES:
            self.assertEqual(simulate(ctx,mode,(True,True,True,True))["moved"],0)


class ReturnedCamera(Synthetic):
    def request(self,prompt,data,images):
        self.calls+=1
        if self.calls==1:
            return dict(action=dict(type="move",goal="S1"),
                  work=dict(sweep=list(FRONTS),after_survey=list(self.schedule.follow),finish="H",
                      detail_if=self.spec.rule,on_read="each",on_follow="each"))
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.08)
        q,=data["question_photos"]
        view=q["view"]
        source=q["image_id"]
        if read(self.root/(source+".json"))["key"]!=view:
            raise ValueError("Unexpected camera binding")
        # The requested S view has no obstruction. Recheck on D is mandatory.
        return dict(records=[dict(object_id=view,evidence_image_id=source,
                                  facts={self.spec.name(view):False})])


def live(mode,reverse=False,*,closed=False):
    """Use the ordinary V8 decision, observation and completion functions."""
    c=make(reverse)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg=config(22)
        settings=dict(policy=dict(c.policy,resolved_timing=mode),timing_scope=c.scope,
                      inspection=c.schema,motion_budget=c.motion)
        flight=Flight(root/"flight")
        flight.visited={}
        flight.goals=c.prices.goals
        def admit(goal):
            if closed and flight.active=="S2" and goal==flight.goals["D1"]:
                raise ValueError("No direct move from second front")
            return True
        flight.platform.check_goal=admit
        robot=control.RowRobot(flight,c.prices.prior,settings,root)
        actor=ReturnedCamera("flexed",c.schema,())
        actor.root,actor.schedule=root,c.plan
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="controller")):
            result,_=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,c.deadline,
                      model=actor,trace=Timeline(root/"trace.jsonl"),method="flexed",
                      settings=settings,started=monotonic())
        return result,flight.route,lines(root/"scheduler.jsonl"),robot.ledger.violations


class Integrated(TestCase):
    def test_no_shortcut_when_live_map_refuses_it(self):
        result,route,log,violations=live("adaptive",closed=True)
        self.assertEqual(result["outcome"],"accepted")
        self.assertFalse(violations)
        self.assertEqual(route[:4],["S1","S2","S1","D1"])
        self.assertTrue(any(row.get("stage")=="returned" and row["selected"]=="restore" for row in log))

    def test_same_feedback_does_not_drop_the_required_detail(self):
        out,r1,l1,v1=live(None)
        new,r2,l2,v2=live("adaptive")
        self.assertFalse(v1 or v2)
        for answer in (out,new):
            self.assertEqual(answer["outcome"],"accepted")
            self.assertEqual({r["object_id"] for r in answer["records"]},
                       {k+str(i) for k in ("S","D") for i in range(1,5)})
        self.assertTrue(any(r["event"]=="restore-after-advance" for r in l1))
        self.assertTrue(any(r.get("stage")=="returned" and r["selected"]=="direct" for r in l2))
        self.assertLess(len(r2),len(r1))
        self.assertEqual(r2[-1],"H")
