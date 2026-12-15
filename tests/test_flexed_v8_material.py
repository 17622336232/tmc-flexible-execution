"""Same V8 scheduling entry, public capabilities and real native loop. No network."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.conditional_choice import Prefix,reserve,select,Calendar,support
from research.flexed_v8.conditional_material import Source,limit_payload
from research.flexed_v8.experience import Sample
from research.flexed_v8.paired_choice import Window
from research.flexed_v8.referee import read,lines
from research.flexed_v8.task_constraints import partial_plan
from scripts.flexed_v8_generalization import path,validate
from scripts.flexed_v8_material_protocol import GROUPS,trial
from test_flexed_v8_timing_protocol import make,proposal,clock,Camera,SITES,SIDES,GOALS


def trace(n,history,*,bits=(2,4,4,3),mode="each",follow="each",partial=False,damage=None,
          trace_camera=Camera,**flags):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg,settings,r=make(root,n,history=history)
        settings["policy"].update(flags)
        class PublicCamera(trace_camera):
            def request(self,prompt,data,images):
                self.packets.append((data,[i["label"] for i in images],r.ledger.facts))
                response=super().request(prompt,data,images)
                if self.calls==1 and partial:
                    response["work"].update(sweep=["S1","S2"])
                    response["work"].pop("after_survey")
                return response
        actor=PublicCamera("flexed",r.inspection,bits)
        actor.root,actor.n,actor.mode,actor.follow=root,{40:38,42:35}.get(n,n),mode,follow
        actor.damage,actor.packets=damage,[]
        with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="controller")):
            result,_=control.run(r,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                  model=actor,trace=Timeline(root/"timeline.jsonl"),method="flexed",settings=settings,started=monotonic())
        log=lines(root/"scheduler.jsonl")
        assert result["outcome"]=="accepted" and r.active()=="H" and not r.ledger.violations
        shots=[k["key"] for k in r.flight.frames.values()]
        return result,r.flight.route,log,actor.packets,shots


class PublicContract(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.cfg,self.params,self.robot=make(self.root,39,history=clock("box_count",[1]*6,9))
        self.opt=self.params["policy"]
        self.task=self.cfg["instruction"]
        self.reply=proposal(self.robot.inspection)
        self.plan=partial_plan(self.robot,self.reply,self.task)
        self.frame=Window("S1",719.,239.,13,True)

    def test_embedded_registration_and_partial_offer(self):
        for n in GROUPS:
            cfg=read(path(n))
            self.assertEqual(cfg,trial(n))
            self.assertEqual(validate(cfg),n)
            with self.assertRaises(ValueError):
                validate(dict(cfg,local_photography=not cfg["local_photography"]))
        self.assertFalse(set(self.params)&{"seed","task_id","id","answers","family"})
        job=dict(sweep=["S1"],detail_if=self.robot.inspection.rule,finish="H")
        offer=lambda **changes:partial_plan(self.robot,dict(self.reply,work=dict(job,**changes)),self.task)
        self.assertEqual(set(offer().order),set(SITES))
        self.assertEqual(set(offer().follow),set(SIDES))
        self.assertEqual(offer().order[0],"S1")
        for change in (dict(on_read="cancel"),dict(on_follow="cancel"),dict(finish=None),
                       dict(detail_if="always"),dict(sweep=["S2"]),dict(sweep=["S1","S1"]),
                       dict(sweep=["S1","D2"]),dict(after_survey=["D1","D1"]),dict(after_survey=None),
                       dict(sweep=["S1","S5"]),dict(revoke=True)):
            self.assertIsNone(offer(**change))
        self.assertIsNone(partial_plan(self.robot,self.reply,self.task+" No early photos."))
        self.assertIsNone(partial_plan(self.robot,dict(self.reply,work=None),self.task))

    def test_private_exposure_never_authorizes_its_own_request(self):
        r=self.robot
        self.assertFalse(r.may_capture("D1"))
        r.move("S1")
        self.assertFalse(r.may_capture("D1"))
        front,_=r.observe()
        self.assertTrue(r.may_capture("D1"))
        self.assertFalse(r.may_capture("D2"))
        self.assertFalse(r.ledger.permits("D1"))
        r.move("D1")
        held=r.observe()
        src=Source.capture(r,held)
        self.assertFalse(src.check(r,held,for_read=True))
        meta={"front":front,"near":held[0]}
        payload=dict(authorized_task=self.task,current_image_id="near",recent_images=[dict(image_id="front")])
        filtered,attached=limit_payload(r,payload,[1,2],dict(meta))
        self.assertEqual(attached,[1])
        self.assertNotIn("current_image_id",filtered)
        with self.assertRaises(ValueError):
            limit_payload(r,dict(payload,question_photos=[dict(view="D1",image_id="near")]),[1,2],dict(meta))
        with self.assertRaises(ValueError):
            limit_payload(r,dict(payload,authorized_task="different"),[1,2],dict(meta))
        row=dict(object_id="S1",facts={"box_count":2},evidence_image_id="front")
        self.assertEqual(r.ledger.accept(dict(records=[row]),dict(front=front),monotonic()),["S1"])
        self.assertTrue(src.check(r,held,for_read=True))
        self.assertFalse(src.check(r,(dict(held[0],data=b"changed"),held[1]),for_read=True))
        self.assertEqual(limit_payload(r,payload,[1,2],dict(meta))[1],[1,2])
        r.flight.platform.evidence_scene_epoch=lambda:"changed"
        self.assertFalse(src.check(r,held,for_read=True))

    def test_joint_fallback_includes_restore_and_counts_retry_once(self):
        # The incoming response, two future readings, one handback.
        rem={(("S1",),("S2",),("S3",))}
        for remaining,available,expected in ((4,False,True),(4,True,False),(3,False,False),(5,True,True)):
            frame=replace(self.frame,sends=remaining,repair_available=available)
            self.assertEqual(reserve(rem,frame,GOALS,self.opt)["ok"],expected)
        rem={(("S4",),("D4",)),(("S4",),)}
        frame=replace(self.frame,at="S4",motion=35.)
        self.assertTrue(reserve(rem,frame,GOALS,self.opt)["ok"])
        veto=reserve(rem,frame,GOALS,self.opt,Prefix("P",("D4",)))
        self.assertFalse(veto["ok"])
        self.assertGreaterEqual(veto["recovery_motion"],40.)
        self.assertTrue(reserve(rem,replace(frame,motion=200.),GOALS,self.opt,Prefix("P",("D4",)))["ok"])

    def test_survival_rank_censoring_and_absolute_costs(self):
        rows=[dict(r,rank=1) for r in clock("identity_match",[True,False,False,False],6)]
        def run(known,age):
            return support(self.plan,known,("S1",),"identity_match",rows,age,self.opt)
        self.assertTrue(run({},1.)[0])
        self.assertFalse(run({"S1":False},1.)[0])
        self.assertFalse(run({},6.)[0])
        rows.append(dict(rows[0],duration=3.,status="timeout",outcome=[]))
        self.assertFalse(run({},3.)[0])
        cal=Calendar(self.plan,self.robot.inspection,self.frame,self.robot.costs,self.opt,0)
        route=(("S1",),("D1",))
        for kind in ("censored","failed","unresolved"):
            p=cal.price(Prefix("W"),route,Sample("x","b",5.,(),kind),repairable=False)
            self.assertEqual((p.lower,p.failure_high),(self.frame.seconds,1.))
        stalled=Sample("x","b",5.,(),"unresolved")
        self.assertGreater(cal.price(Prefix("W"),route,stalled).lower,5+self.opt["service_bound"])
        safe=Calendar(self.plan,self.robot.inspection,replace(self.frame,seconds=4.),self.robot.costs,self.opt,0)
        self.assertEqual(safe.price(Prefix("W"),route,Sample("a","b",10.,(1,))).failure_high,1.)

    def test_no_promise_of_a_second_leg_with_low_survival(self):
        # Four supporting layouts now, three after a hypothetical shutter.
        rows=clock("box_count",[2,1,1,2],20)
        rows[0]["duration"]=.01
        self.robot.costs.prior["two_views"]=rows
        v=select(self.plan,{},False,self.frame,self.robot.inspection,self.robot.costs,self.opt,0,SITES+SIDES)
        self.assertIn("P+G",v["alternatives"])
        self.assertEqual(v["after_local"]["why"],"no-history-support")
        self.assertNotEqual(v["selected"],"P+G")

class Execution(TestCase):
    def test_p_includes_a_new_conditional_decision_and_original_pixels(self):
        out,route,events,packets,shots=trace(39,clock("box_count",[1]*6,9),partial=True)
        self.assertEqual(route[:3],["S1","D1","S2"])
        self.assertEqual([e["step"] for e in events if e["event"]=="advance"][:2],[2,2])
        self.assertEqual(shots.count("D1"),1)
        self.assertEqual(shots.count("S2"),1)
        self.assertTrue(any(e.get("stage")=="after-shutter" for e in events))
        stored=next(e for e in events if e["event"]=="consumed-material")
        self.assertEqual(stored["at"],"S2")
        submitted=next(r for r in out["records"] if r["object_id"]=="D1")
        self.assertEqual(stored["photo"],submitted["evidence_image_id"])
        data,labels,prior=packets[2]
        self.assertTrue(prior["S1"])
        self.assertEqual(data["question_photos"][0]["image_id"],stored["photo"])
        self.assertNotIn("current_image_id",data)
        self.assertEqual(data["geometry"]["station"],"S2")
        self.assertEqual(len(labels),1)
        self.assertIn("HISTORICAL",labels[0])

    def test_prepared_but_unused_near_photos_never_sent(self):
        out,route,log,packets,shots=trace(39,clock("box_count",[1]*6,9),bits=(4,4,4,4))
        self.assertIn("D1",shots)
        self.assertTrue(any(e["event"]=="unused-material" for e in log))
        self.assertEqual({r["object_id"] for r in out["records"]},set(SITES))
        self.assertEqual(len(packets),5)
        self.assertFalse(any(q["view"].startswith("D") for p,_,_ in packets for q in p.get("question_photos",[])))

    def test_g_keeps_future_primary_when_a_real_local_review_is_due(self):
        out,route,log,packets,shots=trace(39,clock("box_count",[4]*6,4),disable_defer=True)
        self.assertEqual(route[:3],["S1","S2","D1"])
        self.assertEqual(shots.count("S2"),1)
        self.assertEqual(route.count("S2"),1)
        self.assertTrue(any(r["event"]=="consumed-material" and r["site"]=="S2" for r in log))
        self.assertEqual(len(out["records"]),5)

    def test_same_loop_works_without_speculation_and_on_other_scopes(self):
        for n in GROUPS:
            with self.subTest(n=n):
                result,route,events,packets,shots=trace(n,[],partial=True)
                self.assertFalse(any(e["event"]=="advance" for e in events))
                self.assertEqual(route[-1],"H")
                self.assertEqual(len(result["records"]),{39:5,40:2,41:6,42:6}[n])
                if n==41:
                    self.assertEqual(set(route[:4]),set(SITES))
                if n==40:
                    self.assertEqual(route,["S1","D1","H"])

    def test_ablation_keeps_the_same_grant_and_per_question_permissions(self):
        history=clock("box_count",[1]*6,9)
        for flags in (dict(disable_forward=True),dict(disable_material=True),
                      dict(disable_defer=True),dict(disable_experience=True),
                      dict(disable_forward=True,disable_material=True)):
            with self.subTest(flags=flags):
                result,route,events,packets,_=trace(39,history,**flags)
                selected=next(e for e in events if e.get("stage")=="pending")
                self.assertEqual({r["object_id"] for r in result["records"]},set(SITES)|{"D1"})
                self.assertEqual(len(packets),6)
                options=selected["alternatives"]
                if flags.get("disable_material"):
                    self.assertFalse(any(k.startswith("P") for k in options))
                if flags.get("disable_forward"):
                    self.assertFalse(any("G" in k for k in options))
                if flags.get("disable_defer"):
                    self.assertFalse(any("defer" in k for k in options))
                if flags.get("disable_experience"):
                    self.assertEqual(selected["why"],"fixed-priority")
                if len(flags)==2:
                    self.assertEqual(selected["selected"],"W")

class RiskAndTradeoffs(TestCase):
    def test_joint_repair_cost_and_risk_can_veto_fast_group(self):
        from research.flexed_v8.conditional_choice import request_envelope,width_risk
        from research.flexed_v8.paired_choice import first_batch
        from test_flexed_v8_timing_protocol import make_pairs
        with TemporaryDirectory() as tmp:
            cfg,settings,r=make(Path(tmp),42)
            plan=partial_plan(r,proposal(r.inspection),cfg["instruction"])
            frame=Window("S1",710.,239.,13)
            opt=settings["policy"]
            rows=make_pairs(11,1)
            r.costs.prior["series"]=rows
            def run():
                return first_batch(plan,frame,r.inspection,r.costs,opt,r.timing_scope)
            self.assertEqual(run()["selected"],"together")
            rows[0]["envelopes"][0].update(group_status=["unresolved"],matching=False)
            self.assertEqual(run()["selected"],"each")
            self.assertGreater(run()["service_risk"]["risk_delta"],0.)
            self.assertEqual(request_envelope(["unresolved"],720.,True).failure_low,0.)
            for outcomes in (["unresolved","unresolved"],["timeout"],["network_error"]):
                p=request_envelope(outcomes,720.,True)
                self.assertEqual((p.lower,p.upper,p.failure_low),(720.,720.,1.))
            p=request_envelope(["unresolved"],720.,False)
            self.assertEqual((p.lower,p.upper,p.failure_low),(720.,720.,1.))
            self.assertGreater(width_risk(rows,frame,"each",opt)["risk_delta"],0.)

    def test_future_service_timeout_does_not_earn_completion_credit(self):
        with TemporaryDirectory() as tmp:
            rows=clock("box_count",[1]*6,10)
            cfg,settings,r=make(Path(tmp),39,history=rows)
            p=partial_plan(r,proposal(r.inspection),cfg["instruction"])
            opt=settings["policy"]
            def run():
                return select(p,{},False,Window("S1",718.,238.,13,True),r.inspection,r.costs,
                              opt,0.,SITES+SIDES)
            baseline=run()
            self.assertNotEqual(baseline["selected"],"W")
            r.costs.prior["two_views"]=rows+[dict(v,field="asset_id",status="timeout",outcome=[]) for v in rows]
            loss=run()
            self.assertEqual(loss["later_outage_stress"],1.)
            self.assertEqual(loss["selected"],"W")

    def test_multi_primary_return_does_not_force_duplicate_photography(self):
        past=[dict(r,n=4,outcome=[1]*4) for r in clock("box_count",[1]*6,10)]
        out,route,log,packets,shots=trace(39,past,mode="together",follow="together",
                                            partial=True,bits=(1,3,4,1))
        self.assertEqual(route,list(SITES)+["D4","D1","H"])
        self.assertEqual(shots.count("D4"),1)
        self.assertEqual(len(out["records"]),6)
        data,labels,prior=packets[-1]
        self.assertTrue(prior["S1"] and prior["S4"])
        self.assertEqual([q["view"] for q in data["question_photos"]],["D1","D4"])
        self.assertTrue(all("HISTORICAL" in v for v in labels))
        self.assertNotIn("current_image_id",data)
        self.assertEqual(len(packets),3)
