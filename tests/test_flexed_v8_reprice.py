"""One V8 pre-departure policy, actual permissions, the same closed loop."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from research.flexed_v8.conditional_choice import Prefix, local_order, reserve, select
from research.flexed_v8.paired_choice import Plan,Window,service_after_write,first_batch
from research.flexed_v8.receipt_swap import exchange
from research.flexed_v8.submission_cost import mean_credit,setup_ceiling
from research.flexed_v8.task_constraints import bind_relation
from scripts.flexed_v8_generalization import config,validate,path,ARM
from scripts.flexed_v8_material_protocol import RECEIPT_GROUPS,controls,mission_costs,read
from test_flexed_v8_timing_protocol import make,clock,SITES,SIDES,GOALS


def archive(sign=True,duration=6.,size=6):
    rows=clock("cracked",[sign]*size,duration)+clock("asset_id",[True]*size,4.)
    return [dict(x,write_s=1.) for x in rows]


class SameSituation(TestCase):
    def setUp(self):
        root=TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.cfg,settings,self.robot=make(Path(root.name),58,history=archive())
        self.opt=settings["policy"]
        self.plan=Plan(SITES,SIDES,False,False,True,True,True,False,(),self.robot.epoch,
                       gated=True,follow_implicit=True)
        self.frame=Window("S2",650.,215.,12)

    def test_same_observations_different_safe_choices(self):
        # One mandatory return and a local conditional photo are both
        # possible. Vary only prior latency or the frequency of release.
        previous=dict(S1=True,S2=False,S3=False)
        plan=replace(self.plan,follow=SIDES[::-1])
        def decide(positive,delay,permit=True,age=0.):
            self.robot.costs.prior["two_views"]=archive(positive,delay)
            visible=SITES+(("D1","D4") if permit else ("D1",))
            return select(plan,previous,True,Window("S4",650.,220.,11,True),
                          self.robot.inspection,self.robot.costs,self.opt,age,visible,until=float("inf"))
        short=decide(False,1.05)
        low=decide(False,5.)
        high=decide(True,5.)
        self.assertEqual(short["selected"],"W")
        self.assertEqual(low["selected"][0],"G")
        self.assertEqual(low["target"],"D1")
        self.assertEqual(high["selected"][0],"P")
        self.assertEqual(high["target"],"D4")
        self.assertFalse(any(a.startswith("P") for a in decide(True,5.,False)["alternatives"]))
        self.assertEqual(decide(True,5.,age=4.)["selected"],"W")
        self.assertEqual(set(low["alternatives"]),set(high["alternatives"]))
        self.assertTrue(all(q["proof"]["ok"] for q in (low,high)))

    def test_earlier_delays_never_drop_an_obligation(self):
        q=local_order(self.plan,("S2",),Prefix("P",("D2",),True),self.opt)
        self.assertEqual(q.next({"S1":True},True),("S2",))
        self.assertEqual(q.next({"S1":True,"S2":True},True),("D2",))
        self.assertEqual(q.next({"S1":True,"S2":False},True),("S3",))
        for w in q.active_bits({"S1":True}):
            self.assertEqual(sorted(q.route({"S1":True},w,True)),
                             sorted(self.plan.route({"S1":True},w,True)))

    def test_missing_is_a_preference_state_not_a_gpt_plan(self):
        r=self.robot
        cmd=dict(action=dict(type="move",goal="S1"),work=dict(coverage="all",finish="H",
                 detail_if=dict(field="cracked",op="eq",value=True)))
        plan,_=bind_relation(r,cmd,self.cfg["instruction"],typed=True)
        self.assertTrue(plan.follow_implicit and plan.width_implicit)
        self.assertNotIn("after_survey",cmd["work"])
        cmd["work"].update(after_survey=list(SIDES),on_read="each")
        specified,_=bind_relation(r,cmd,self.cfg["instruction"],typed=True)
        self.assertFalse(specified.follow_implicit or specified.width_implicit)
        proposal=Prefix("G",("S2",),True,SIDES[::-1])
        self.assertEqual(local_order(plan,("S1",),proposal,self.opt).follow,SIDES[::-1])
        with self.assertRaises(ValueError):
            local_order(specified,("S1",),proposal,self.opt)
        with self.assertRaises(ValueError):
            local_order(plan,("S1",),replace(proposal,follow=("D1",)),self.opt)

    def test_released_visit_in_front_of_local_primary(self):
        def quote(frame,held=False,options=None):
            return exchange(self.plan,{"S1":True},frame,self.robot.inspection,self.robot.costs,
                            options or self.opt,held=held,until=float("inf"))
        x=quote(self.frame)
        self.assertEqual(x["selected"],"here-first")
        self.assertEqual(x["projected"]["selected"],"G")
        self.assertTrue(x["forward"]["ok"])
        self.assertTrue(x["reference"]["ok"])
        self.assertEqual(quote(self.frame,held=True)["why"],"different-camera-context")
        self.assertEqual(quote(replace(self.frame,sends=1))["selected"],"direct")
        self.assertEqual(quote(replace(self.frame,motion=1))["selected"],"direct")
        self.assertEqual(quote(self.frame,options=dict(self.opt,disable_defer=True))["selected"],"direct")
        self.assertEqual(quote(replace(self.frame,pending=True))["selected"],"direct")
        current=replace(self.plan,priority="S2")
        for w in current.active_bits({"S1":True}):
            original=self.plan.route({"S1":True},w,False)
            swapped=current.route({"S1":True},w,False)
            self.assertEqual(swapped,original[:2][::-1]+original[2:])
        self.robot.costs.prior["two_views"]=archive(size=4)
        self.robot.costs.prior["two_views"][0]["duration"]=1.001
        self.assertEqual(quote(self.frame)["credited_s"],0.)

    def test_remote_failure_keeps_the_real_point_of_dispatch(self):
        p=Prefix("G",("S4",))
        tours={(("S2",),("S4",))}
        frame=replace(self.frame,at="D1",pending=True)
        self.assertFalse(reserve(tours,frame,GOALS,self.opt,p,historical=True)["ok"])
        x=reserve(tours,frame,GOALS,self.opt,p,historical=True,restore_at="D1")
        self.assertTrue(x["ok"])
        self.assertGreater(x["recovery_motion"],self.opt["home_bound"])
        self.assertFalse(reserve(tours,replace(frame,motion=x["recovery_motion"]-.1),GOALS,self.opt,
                                 p,historical=True,restore_at="D1")["ok"])

    def test_no_unknown_upload_is_used_as_an_observed_submission(self):
        pool=archive()
        estimate=setup_ceiling(pool,4)
        self.assertEqual(estimate["upper"],1.)
        self.assertEqual(mean_credit([4.,6.],5.,estimate),3.5)
        self.assertEqual(mean_credit([4.,6.],5.,None),0.)
        self.assertIsNone(setup_ceiling(pool[:3],4))
        self.assertIsNone(setup_ceiling([dict(v,write_s=None) for v in pool],4))
        batch=dict(group=8.,single=[4.5,4.7,4.9,4.8],outcome=[True,False,True,False])
        rows=[dict(n=1,field="blocked",block="a",duration=t,write_s=1.,status="complete",outcome=[b])
              for b,t in zip(batch["outcome"],batch["single"])]
        rows.append(dict(n=4,field="blocked",block="a",duration=8.,write_s=2.,status="complete"))
        self.assertEqual(service_after_write(rows,"blocked","a","together",batch),[6.])
        self.assertEqual(service_after_write(rows,"blocked","a","each",batch)[0],3.5)
        self.assertIsNone(service_after_write(rows+rows,"blocked","a","each",batch))
        self.assertIsNone(service_after_write(rows,"blocked","other","each",batch))


class EqualTask(TestCase):
    def test_shared_protocol_and_balance(self):
        orders=[]
        for n in RECEIPT_GROUPS:
            cfg=read(path(n))
            self.assertEqual(validate(cfg),n)
            self.assertEqual(cfg["model"],"gpt-6.1-terra")
            self.assertEqual(cfg["effort"],"medium")
            self.assertEqual(cfg["per_arm"],14)
            self.assertTrue(controls(cfg)["policy"]["exchange_at_receipt"])
            orders.append(cfg["order"])
        for position in zip(*orders):
            self.assertEqual(set(position),set(ARM))
        self.assertEqual(len({config(n)["transfer"]["scene"] for n in RECEIPT_GROUPS}),3)
        self.assertEqual(mission_costs(config(55),{})["leg_span"],config(55)["policy"]["leg_span"])
        with self.assertRaises(ValueError):
            mission_costs(config(55),{"leg_span":50})

    def test_direct_work_and_persistent_sources_in_the_same_loop(self):
        import gc
        from scripts.flexed_v8_receipt_control import calculate,prior,read
        from scripts.flexed_v8_material_protocol import WRITES
        if not WRITES.exists():
            self.skipTest("Requires frozen local research clocks")
        history=prior(51)
        # Clear objects retained by earlier test fixtures before this timed
        # integration case. Keep GC enabled and the real decision limit intact.
        gc.collect()
        for bits,pair,field in (((False,True,False,False),(2.6,.85),"reordered"),
                                ((True,False,True,False),(7.25,1.45),"stored_motion")):
            a=calculate(51,bits,pair,True,"both",history)
            b=calculate(51,bits,pair,True,"reference",history)
            self.assertGreater(a[field],0,{k:a[k] for k in ("case","mode","expired","cpu_ms")})
            self.assertEqual(a["calls"],b["calls"])
            self.assertEqual(a["issued"],a["predicted"])
            stopped=calculate(51,bits,(5.,5.),True,"both",history)
            self.assertFalse(stopped["P"] or stopped["G"])
