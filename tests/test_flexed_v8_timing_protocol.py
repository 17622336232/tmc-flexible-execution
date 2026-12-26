"""The user owns prohibitions. The controller offers a complete preferred route."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic,sleep
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.paired_choice import decide,first_batch,certificate,Window
from research.flexed_v8.task_constraints import compile_plan
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_generalization import config,path,validate
from scripts.flexed_v8_timing_protocol import controls,PROSPECTIVE
from scripts.flexed_v8_row import public_controls
from test_flexed_v8_paired import SITES,SIDES,Flight,GOALS,Synthetic,observation,costs,supported


def proposal(schema,mode="each",follow="each"):
    work=dict(sweep=list(SITES),after_survey=list(reversed(SIDES)),on_read=mode,on_follow=follow,finish="H")
    if not getattr(schema,"pair_sources",False):
        work.update(detail_if=schema.rule)
    elif "blocked" in schema.properties:
        work.update(keep_if=dict(blocked=False))
    return dict(action=dict(type="move",goal="S1"),work=work)


def make(root,n,*,history=None,parallel=True,combine=True,defer=True):
    cfg=config(n)
    params=public_controls(cfg)
    params["timing_scope"]=replace(params["timing_scope"],parallel=parallel,combine=combine,defer=defer)
    flight=Flight(root/"flight")
    flight.goals=GOALS
    flight.visited={}
    robot=control.RowRobot(flight,costs(history or ()),params,root)
    return cfg,params,robot


def clock(kind,bits,duration=6):
    return [dict(r,field=kind,outcome=[x],duration=duration) for r,x in zip(supported(),bits)]


def make_pairs(singles,group,field="blocked",valid=True):
    return [dict(field=field,block="b%d"%i,incomplete=False,envelopes=[
        dict(single=[float(singles)]*4,group=float(group),matching=valid,outcome=[True]*4)]) for i in range(5)]


class Platform(TestCase):
    def test_separate_timing_from_explicit_preference_and_cancellation(self):
        for n in PROSPECTIVE:
            with TemporaryDirectory() as tmp:
                cfg,opts,r=make(Path(tmp),n)
                self.assertEqual(validate(read(path(n))),n)
                self.assertEqual(opts,controls(cfg))
                self.assertFalse(set(opts)&{"seed","family","id","outcome","policy_id","tests"})
                task=cfg["instruction"]
                msg=proposal(r.inspection)
                act=compile_plan(r,msg,task)
                self.assertTrue(act and act.advance and not act.batch)
                self.assertIsNone(compile_plan(r,msg,task+" Wait here."))
                for item in (dict(on_pair_leg="cancel"),dict(on_survey="cancel"),dict(after_survey=[]),
                             dict(on_read="cancel"),dict(sweep=["S2","S3","S4","S1"]),dict(finish="S1")):
                    self.assertIsNone(compile_plan(r,dict(msg,work=dict(msg["work"],**item)),task))
                self.assertIsNone(compile_plan(r,dict(msg,action=dict(msg["action"],immediate=True)),task))
                self.assertIsNone(compile_plan(r,dict(msg,action=dict(msg["action"],cancel=True)),task))
                r.timing_scope=replace(r.timing_scope,parallel=False,combine=False,defer=False)
                locked=compile_plan(r,msg,task)
                self.assertTrue(locked and not locked.advance and not locked.delay)
                self.assertIsNone(compile_plan(r,proposal(r.inspection,"together"),task))
                r.flight.platform.evidence_scene_epoch=lambda:"other"
                self.assertIsNone(compile_plan(r,msg,task))

    def test_derived_hint_is_not_a_physical_observation_or_a_permission(self):
        for n in (35,38):
            with self.subTest(n=n),TemporaryDirectory() as tmp:
                cfg,params,r=make(Path(tmp),n)
                task=cfg["instruction"]
                def offer(hint,**extra):
                    msg=proposal(r.inspection)
                    msg["work"].update(keep_if=hint,**extra)
                    return compile_plan(r,msg,task)
                self.assertEqual(offer({"possible":True}),offer({}))
                self.assertEqual(offer({"possible":False}),offer({}))
                self.assertEqual(offer({"possible":True}).filters,())
                for invalid in ({"unknown":True},{"possible":1},{"possible":"yes"},[True]):
                    self.assertIsNone(offer(invalid))
                self.assertIsNone(offer({"possible":True},on_read="cancel"))
                self.assertIsNone(offer({"possible":True},on_pair_leg="cancel"))
                self.assertIsNone(offer({"asset_id":"unknown"}))
                if r.inspection.single_target:
                    target=r.inspection.target
                    self.assertEqual(offer({"asset_id":target}),offer({}))
                    self.assertIsNone(offer({"asset_id":target},on_read="cancel"))
                    self.assertIsNone(offer({"asset_id":target,"ignore_checkpoint":True}))
                else:
                    self.assertIsNone(offer({"asset_id":r.inspection.registry[0]}))
                if n==35:
                    self.assertEqual(offer({"blocked":False}).filters,(("blocked",False),))
                    r.costs.prior["series"]=make_pairs(10,4)
                    out=first_batch(offer({"possible":True}),Window("S1",695.,230.,13),
                                    r.inspection,r.costs,params["policy"],r.timing_scope)
                    self.assertEqual(out["why"],"no-release-estimate")
                    self.assertFalse(out["changed"])

    def test_refused_or_ended_offer_does_not_request_another_plan(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg,params,r=make(root,38)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="base")):
                loop=control.Loop(r,root,"flexed",params)
            calls=[]
            def ordinary(prompt,payload,images):
                calls.append(prompt)
                return dict(action=dict(type="move",goal="S1"),work=None)
            model=SimpleNamespace(request=ordinary)
            trace=Timeline(root/"timeline.jsonl")
            for number in (1,2,3):
                loop.step=number
                out,move=loop.linked.ordinary(model,dict(current_image_id="image",
                        authorized_task=cfg["instruction"]),[],None,trace)
                self.assertIsNone(loop.linked.plan)
                self.assertIsNone(move)
                self.assertEqual(out["action"]["goal"],"S1")
            self.assertIn("on_read",calls[0])
            self.assertTrue(all(t.startswith("base") and "on_read" not in t for t in calls[1:]))

    def test_preference_can_change_only_with_a_matched_proof(self):
        with TemporaryDirectory() as tmp:
            cfg,params,r=make(Path(tmp),35)
            frame=Window("S1",695.,230.,13)
            def run(s,g,mode="each",valid=True,time=frame,**changes):
                plan=compile_plan(r,proposal(r.inspection,mode),cfg["instruction"])
                r.costs.prior["series"]=make_pairs(s,g,valid=valid)
                return first_batch(plan,time,r.inspection,r.costs,params["policy"],replace(r.timing_scope,**changes))
            self.assertEqual(run(9,6)["selected"],"together")
            self.assertEqual(run(3,27,"together")["selected"],"each")
            self.assertEqual(run(4,12)["selected"],"each")
            self.assertFalse(run(9,6,valid=False)["changed"])
            self.assertFalse(run(9,6,combine=False)["changed"])
            self.assertFalse(run(9,6,time=replace(frame,sends=2))["changed"])
            self.assertFalse(run(9,6,time=replace(frame,motion=7.))["changed"])

    def test_collective_requires_all_before_triggering(self):
        with TemporaryDirectory() as tmp:
            cfg,params,r=make(Path(tmp),37,history=clock("box_count",[1,2,1,3,2,2]))
            plan=compile_plan(r,proposal(r.inspection),cfg["instruction"])
            facts={"S1":False,"S2":False}
            cases=list(plan.active_bits(facts))
            self.assertEqual(len(cases),15)
            for bits in cases:
                tour=plan.route(facts,bits,False)
                self.assertEqual(tour[:2],(("S3",),("S4",)))
                self.assertEqual({k for group in tour[2:] for k in group},{opposite(k) for k,v in bits.items() if v})
            # Even a strong posterior about the final answer may not release
            # any follow-up position before the corresponding real receipt.
            frame=Window("S4",540.,195.,10,True)
            result=decide(plan,dict(facts,S3=False),False,frame,r.inspection,r.costs,params["policy"],.2)
            self.assertEqual(result["selected"],"wait")
            self.assertFalse(r.ledger.permits("D3"))

    def test_multicondition_eligibility_cannot_be_predicted(self):
        with TemporaryDirectory() as tmp:
            cfg,params,r=make(Path(tmp),36,history=clock("box_count",[1]*6))
            plan=compile_plan(r,proposal(r.inspection),cfg["instruction"])
            frame=Window("S1",706.,234.,13,True)
            for age in (0.,3.,7.):
                result=decide(plan,{},False,frame,r.inspection,r.costs,params["policy"],age)
                self.assertNotIn("D1",result.get("target",""))
                self.assertFalse(r.ledger.permits("D1"))
            self.assertFalse(certificate(plan,{},False,replace(frame,sends=2),r.costs.goals,params["policy"])["ok"])


class Camera(Synthetic):
    def request(self,prompt,data,images):
        self.calls+=1
        assert self.calls<=14
        if self.calls==1:
            assert "on_pair_leg" not in prompt and "work" in prompt
            return proposal(self.spec,self.mode,self.follow)
        assert "question_photos" in data
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.075)
        rows=[]
        for q in data["question_photos"]:
            k=q["view"]
            source=q["image_id"]
            assert read(self.root/(source+".json"))["key"]==k
            assert q["field"]==self.spec.name(k)
            if self.n==35:
                rows.append(observation(33,k,source))
            elif self.n==38:
                row=observation(34,k,source)
                if k.startswith("S"):
                    r=row["facts"]["reading"]
                    r["possible"]=r["asset_id"]==self.spec.target
                rows.append(row)
            else:
                val=self.bits[int(k[1:])-1] if k.startswith("S") else "BAY-0"+k[1:]
                rows.append(dict(object_id=k,evidence_image_id=source,facts={q["field"]:val}))
        if self.calls==2 and self.damage=="missing":
            assert len(rows)==4
            self.original_q=rows[1]["evidence_image_id"]
            return dict(records=rows[:1]+rows[2:])
        if self.calls==3 and self.damage=="missing":
            assert len(rows)==1 and rows[0]["evidence_image_id"]==self.original_q
            assert "HISTORICAL" in images[0]["label"]
            assert "current_image_id" not in data
            assert [v["image_id"] for v in data["recent_images"]]==[self.original_q]
        return dict(records=rows)


def trial(n,bits,mode="each",follow="each",history=None,series=None,damage=None,**rules):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg,settings,r=make(root,n,history=history,**rules)
        r.costs.prior["series"]=series or []
        actor=Camera("flexed",r.inspection,bits)
        actor.root,actor.n,actor.mode,actor.follow=root,n,mode,follow
        actor.damage=damage
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="controller")):
            result,_=control.run(r,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                  model=actor,trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=settings,started=monotonic())
        log=lines(root/"scheduler.jsonl")
        assert result["outcome"]=="accepted" and r.active()=="H" and not r.ledger.violations
        return result,r.flight.route,log


class Execution(TestCase):
    def test_two_domains_same_loop_and_prohibited_leg(self):
        for n in (35,36,37):
            for mode in ("each","together"):
                with self.subTest(n=n,mode=mode):
                    r,route,events=trial(n,[2,4,4,3],mode,"each",parallel=False)
                    sources={v["object_id"] for v in r["records"]}
                    details={35:{"D1","D3"},36:{"D1"},37:{"D2","D3"}}[n]
                    self.assertEqual(sources,set(SITES)|details)
                    self.assertFalse(any(e['event']=="advance" for e in events))
                    if n==37:
                        self.assertEqual(route[:4],list(SITES))

    def test_only_one_missing_image_reissued_and_no_visit(self):
        for n in (35,36,37):
            with self.subTest(n=n):
                result,route,log=trial(n,[2,4,4,3],mode="together",damage="missing")
                original=next(row for row in result["records"] if row["object_id"]=="S2")
                requests=[row for row in log if row["event"]=="clarify-existing"]
                self.assertEqual(len(requests),1)
                self.assertEqual(requests[0]["sources"],[original["evidence_image_id"]])
                self.assertEqual(requests[0]["views"],["S2"])
                self.assertEqual(route.count("S2"),1)
                self.assertFalse(any(v["event"]=="pair-handback" for v in log))

    def test_search_does_not_borrow_unrelated_delay_history(self):
        result,route,events=trial(38,(),history=supported(False))
        self.assertEqual(route,["S1","S2","S3","S4","D4","H"])
        self.assertFalse(any(e["event"]=="advance" for e in events))
        self.assertEqual(len(result["records"]),5)

    def test_same_plan_changes_execution(self):
        bits=[2,4,4,3]
        history=supported(False)
        ordinary,_,locked=trial(35,bits,history=history,parallel=False)
        early,_,live=trial(35,bits,history=history)
        self.assertEqual({e["object_id"]:e["facts"] for e in ordinary["records"]},
                         {e["object_id"]:e["facts"] for e in early["records"]})
        self.assertNotEqual([e["object_id"] for e in ordinary["records"]],[e["object_id"] for e in early["records"]])
        self.assertTrue(any(e["event"]=="postponed" for e in live))
        self.assertFalse(any(e["event"]=="advance" for e in locked))
        self.assertTrue(any(e["event"]=="advance" for e in live))
        _,_,joined=trial(35,bits,series=make_pairs(9,6))
        self.assertTrue(any(e["event"]=="selection" and e.get("changed") for e in joined))
