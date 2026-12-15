"""Controlled prefix, authorization, failures, and cost updates. No online dependencies."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from research.flexed_v8.frontier_batches import propose
from research.flexed_v8.mobile import Costs
from research.flexed_v8.pair_schedule import estimate
from research.flexed_v8.role_timing import amount,clock_source,continuation_upper,timeline
from scripts.flexed_v8_sweep_lab import DelayedGrant,modified_clock,trial
from test_flexed_v8_short_row import S,POSES,OPTIONS
from test_flexed_v8_packet_risk import mixed,deadline

OPT=dict(OPTIONS,resume_width=True,refresh_short_suffix=True,
         price_record_followups=True,measured_front_cost=True,dispatch_clock=True)
LATE=replace(S,order=S.order[:4],facts={"S1":False},at="S2",images=3)
LAG=dict(width=3,group="prior",settled=True,elapsed=11.,service=6.,followup=4.)


def sample():
    h=mixed()
    for j,v in enumerate(h["adjacent_surveys"]):
        v.setdefault("case","extra%d"%j)
    deadline(h["adjacent_surveys"][-1])
    h["front_release_delays"]=[]
    return h


def priced(h,active=LATE,consent=True,method="flexed",**opt):
    c=Costs(POSES,h)
    c.feedback=[("S1",5.)]
    return propose(active,c,dict(OPT,**opt),method,consent)


class LivePrefix(TestCase):
    def test_only_actual_ordered_receipts_unlock_transfer(self):
        c=Costs(POSES,sample())
        for v in ([],[("S2",3.)],[("S1",0.)],[("S1",float("nan"))],[("S1",99.)],
                  [("S1",3.),("S2",2.)],[("S1",None)],["S1"],[("S1",True)]):
            c.feedback=v
            self.assertEqual(clock_source(LATE,c,OPT),4)
        c.feedback=[("S1",4.)]
        self.assertEqual(clock_source(LATE,c,OPT),6)
        for args in (dict(facts={}),dict(facts={"S1":0}),dict(facts={"S1":True,"D1":"ok"}),
                     dict(at="S3"),dict(images=2)):
            self.assertEqual(clock_source(replace(LATE,**args),c,OPT),4)
        self.assertEqual(priced(sample(),consent=False)["why"],"no-scope")
        self.assertEqual(priced(sample(),refresh_short_suffix=False)["why"],"insufficient-support")
        self.assertEqual(priced(sample(),replace(LATE,sends=1))["why"],"joint-budget")
        self.assertEqual(priced(sample(),replace(LATE,remaining=1.))["why"],"joint-budget")

    def test_final_delay_is_not_charged_twice(self):
        self.assertIsNone(continuation_upper({},True))
        f=lambda rows:continuation_upper(dict(front_release_delays=rows),True)
        joint=f([LAG,dict(LAG,elapsed=10.)])
        self.assertEqual(joint,{2:0.,3:11.})
        self.assertIsNone(f([dict(LAG,settled=False),LAG])[3])
        for bad in (None,"",{},dict(LAG,width=1),dict(LAG,service=9.),dict(LAG,elapsed=float("inf"))):
            self.assertIsNone(f([bad]))
        one=timeline([3],[3.,3.],.4,{2:8.,3:9.},joint[3])
        self.assertAlmostEqual(amount(one,[]),17.8)
        pair=timeline([2],[3.],.4,{2:8.,3:9.},11.,last_pair=10.)
        self.assertAlmostEqual(amount(pair,[]),13.4)
        h=sample()
        self.assertEqual(priced(h)["selected"],"combine")
        h["front_release_delays"]=[LAG]
        d=priced(h)
        self.assertEqual(d["selected"],"single")
        row,=[x for x in d["estimates"] if x["widths"]==[3]]
        self.assertEqual(row["terminal_stress_s"],11.)
        h["front_release_delays"]=[dict(LAG,settled=False,elapsed=None)]
        self.assertFalse(any(x["widths"]==[3] for x in priced(h)["estimates"]))

    def test_actual_obligation_changes_choice_not_permission(self):
        h=sample()
        owe=replace(LATE,facts={"S1":True})
        yes,no=priced(h),priced(h,owe)
        self.assertEqual((yes["selected"],no["selected"]),("combine","single"))
        self.assertEqual([v["widths"] for v in yes["estimates"]],[v["widths"] for v in no["estimates"]])
        self.assertTrue(all("upper-released" in v["timing_scenarios"] for v in no["estimates"]))
        self.assertEqual(owe.work(),["S2","S3","S4","D1"])
        self.assertEqual(priced(h,owe,method="without-history")["selected"],"combine")
        raw=deepcopy(h)
        self.assertEqual(priced(modified_clock(h,12.),owe)["selected"],"combine")
        self.assertEqual(priced(modified_clock(h,3.))["selected"],"single")
        self.assertEqual(h,raw)
        deadline(h["triple_surveys"][-1])
        self.assertEqual(priced(h)["selected"],"single")

    def test_full_controller_awaits_grant_and_binds_closeups(self):
        for flag in (False,True):
            q=trial(sample(),(flag,True,False,False),actor_type=DelayedGrant,**OPT)
            self.assertTrue(q["complete"])
            self.assertEqual(q["questions"][0],["S1"])
            self.assertEqual(q["declines"][0]["why"],"no-scope")
            self.assertEqual(len(q["questions"][1]),1 if flag else 3)
            self.assertEqual(q["records"],5+int(flag))
            self.assertEqual(q["order"][-1],"H")
            self.assertEqual("D1" in q["order"],flag)

    def test_cost_update_is_local_and_does_not_mutate_the_prior(self):
        h=sample()
        h["legs"]=[dict(meters=2.,seconds=t,returning=False) for t in (2.,2.,2.,3.,3.,3.,3.)]
        c=Costs(POSES,h)
        self.assertEqual(c.travel("S1","S2"),2.)
        self.assertEqual(c.front_duration("S1","S2",4),3.)
        c.update("S1","S2",4.)
        self.assertEqual(c.front_duration("S2","S3",4),3.25)
        c.update("S1","S3",8.)
        self.assertEqual(c.front_duration("S2","S3",4),3.25)
        self.assertEqual(len(h["legs"]),7)
        self.assertEqual(Costs(POSES,h).front_duration("S2","S3",4),3.)
        self.assertEqual(c.front_duration("S2","S3",9),c.travel("S2","S3"))

    def test_missing_calibration_key_declines_local_pair(self):
        self.assertEqual(estimate(LATE,Costs(POSES,mixed()),OPT)["reason"],"unsupported-pair")

class FinalOrder(TestCase):
    def test_three_repairs_do_not_cover_an_additional_command(self):
        from research.flexed_v8.frontier_batches import catalogue,due
        cfg=dict(OPT,reserve_terminal_order=True)
        def triad(state,opt):
            row,=[q for q in catalogue(state,opt) if len(q["packets"])==1]
            return row
        narrow=replace(LATE,sends=8)
        self.assertEqual(triad(narrow,OPT)["sends"],8)
        ordinary=triad(narrow,cfg)
        self.assertFalse(ordinary["ok"])
        self.assertEqual((ordinary["sends"],ordinary["seconds"]),(9,527.))
        delegated=triad(replace(narrow,local_detail=True),cfg)
        self.assertTrue(delegated["ok"])
        self.assertEqual((delegated["sends"],delegated["seconds"]),(8,488.))
        self.assertTrue(due(delegated,cfg,0,remaining=500.,motion=220.,slots=7,pending=True)["ok"])
        self.assertFalse(due(delegated,cfg,0,remaining=500.,motion=220.,slots=6,pending=True)["ok"])
        for method in ("flexed","without-history"):
            decision=priced(sample(),narrow,method=method,reserve_terminal_order=True)
            self.assertEqual(decision["why"],"joint-budget")

    def test_same_terminal_answer_at_single_and_grouped_boundaries(self):
        from scripts.flexed_v8_sweep_lab import RecordLast
        class Narrow(RecordLast):
            limit=10
        class Permitted(Narrow):
            local=True
        history=modified_clock(sample(),12.)
        for policy,actor,ok,chosen in ((False,Narrow,False,True),(True,Narrow,False,False),
                                       (True,Permitted,True,True),(True,RecordLast,True,True)):
            task=trial(history,(False,True,True,True),actor_type=actor,missed=("D2",)*3,
                       reserve_terminal_order=policy,**OPT)
            self.assertEqual(task["complete"],ok)
            self.assertEqual(bool(task["priced"]),chosen)
            self.assertEqual(task["follow_used"],not actor.local)
            if ok:
                self.assertEqual(task["dispatches"],10 if actor.local else 11)

    def test_other_capacity_checks_keep_active_local_consent(self):
        from research.flexed_v8 import inbound,pair_schedule
        cfg=dict(OPT,reserve_terminal_order=True)
        for order in (S.order[:3],S.order[:3][::-1]):
            for local in (True,False):
                state=replace(S,order=order,at=order[0],sends=7,local_detail=local)
                single=inbound.capacity(state,order[1],cfg)
                self.assertEqual((single["sends"],single["ok"]),(8-int(local),local))
                pair=pair_schedule.capacity(replace(state,sends=9),cfg)
                pending=pair_schedule.capacity(replace(state,at=order[1],sends=8,
                    remaining=684.,motion_left=220.),cfg,sent=True)
                self.assertEqual((pair["ok"],pending["ok"]),(local,local))
                self.assertEqual(pair["sends"],pending["sends"]+1)

    def test_reverse_local_order_is_charged_after_a_record(self):
        from research.flexed_v8 import inbound,pair_schedule,survey_reserve
        cfg=dict(OPT,reserve_terminal_order=True)
        for n,quote in ((3,512.5),(4,618.25)):
            order=S.order[:n][::-1]
            state=replace(S,order=order,at=order[0],local_detail=True)
            self.assertEqual(inbound.capacity(state,order[1],cfg)["seconds"],quote)
            if n==3:
                self.assertEqual(pair_schedule.capacity(state,cfg)["seconds"],600.75)
        state=replace(state,facts={"S4":True,"S3":False},at="S2",remaining=536.,sends=8,motion_left=200.)
        p=survey_reserve.reserve(state,cfg,committed=True)
        self.assertEqual(p["why"],"time")
        self.assertEqual(p["first_violation"]["seconds"],540.25)
        pending=("S2","S1")
        readings=survey_reserve.packets(pending)
        costs=survey_reserve.compile_load(state,cfg,pending,False,(),True,readings)
        for bits in ((True,True),(True,False),(False,True),(False,False)):
            for missing in ((),("S2",),("S1",)):
                self.assertEqual(costs(bits)(missing),
                    survey_reserve.load(state,cfg,pending,False,bits,missing,buffered=True))

class ConditionalDetail(TestCase):
    def setUp(self):
        from research.flexed_v8.referee import read
        from scripts.flexed_v8_row import stops
        self.opt=dict(read("config/flexed_v8_mobile_22.json")["policy"],
                      link_detail_capacity=True,reserve_terminal_order=True)
        self.h=sample()
        self.h["released_detail_pairs"]=[dict(group=str(i),duration=6.,ok=True)for i in range(4)]
        self.s=replace(LATE,sends=8)
        self.costs=Costs(stops(4),self.h)

    def test_one_slot_only_with_both_proofs(self):
        def select(s=self.s,mode="flexed",grant=True,**changes):
            return propose(s,self.costs,dict(self.opt,**changes),mode,True,released_pair=grant)
        before=deepcopy(self.s.facts)
        for method in ("flexed","without-history"):
            ok=select(mode=method)
            self.assertEqual(ok["why"],"conditional-detail-reserve")
            self.assertEqual(ok["proof"]["packets"],[["S2","S3","S4"]])
            self.assertEqual(ok["proof"]["tail"]["detail_partitions"],2)
            self.assertEqual(ok["proof"]["sends"],8)
            self.assertEqual(ok["proof"]["recover_fields"],3)
            self.assertEqual(select(mode=method,grant=False)["why"],"joint-budget")
            for arg in (dict(sends=7),dict(facts={"S1":True}),dict(motion_left=148.),dict(remaining=612.25)):
                self.assertEqual(select(replace(self.s,**arg),method)["selected"],"single")
        self.assertEqual(self.s.facts,before)
        for args in (dict(link_detail_capacity=False),dict(pair_details=False),
                     dict(guarded_detail_route=False),dict(leg_span=1.)):
            self.assertEqual(select(**args)["why"],"joint-budget")
        self.h["released_detail_pairs"][-1]["ok"]=False
        self.assertEqual(select()["selected"],"single")

    def test_authorized_shared_omissions_reached_in_the_normal_loop(self):
        from scripts.flexed_v8_sweep_lab import RecordLast
        class Subject(RecordLast):
            limit=10
            def __init__(self,*args):
                super().__init__(*args)
                self.scope.update(on_order="any_released",on_pair="released_pair")
        for mode in ("flexed","without-history"):
            for failures in (("S4","S4","D2"),("D2",)*3,("S3","S4","S4")):
                e=trial(self.h,(False,True,True,True),method=mode,actor_type=Subject,
                        missed=failures,**self.opt)
                self.assertTrue(e["complete"])
                self.assertTrue(e["follow_used"])
                self.assertEqual(e["dispatches"],10)
                used=sum(k.startswith("S") for k in failures)
                self.assertEqual(e["shared_allowances"],[(used,3-used)])
                self.assertEqual(len(e["linked_steps"]),1)
                self.assertEqual(set(e["order"]),{"H","S1","S2","S3","S4","D2","D3","D4"})
                self.assertTrue(any(len(v)==2 and v[0].startswith("D") for v in e["questions"]))

    def test_revoked_grant_is_not_reissued_by_a_new_observation(self):
        from research.flexed_v8.detail_pair import DetailContinuation
        from research.flexed_v8.intent import Intention
        from types import SimpleNamespace as Obj
        manager=DetailContinuation()
        scope=Intention(self.s.order,on_owed=True,on_pair=True,on_order=True)
        manager.track_front(("S2","S3","S4"),scope)
        loop=Obj(step=3,ledger=Obj(offer=scope.order),robot=Obj(intent=replace(scope,on_pair=False)))
        manager.front_receipt(loop,{},dict(action={"type":"record"}),{})
        self.assertIsNone(manager.last_front)
        loop.robot.intent=scope
        manager.front_receipt(loop,{},dict(action={"type":"record"}),{})
        self.assertIsNone(manager.last_front)
        self.assertEqual(manager.misses,3)

class LocalService(TestCase):
    def test_elapsed_times_change_future_prices_only(self):
        from research.flexed_v8.role_timing import recent_prices
        profile={str(i):dict(center=6.,low=4.,high=9.,groups=4) for i in range(1,7)}
        self.assertEqual(recent_prices(profile,[5.],[2,3,6]),[-.25]*3)
        self.assertEqual(recent_prices(profile,[44.],[2]),[.75])
        self.assertIsNone(recent_prices(profile,[float("nan")],[2]))
        self.assertIsNone(recent_prices(profile,[],[2]))
        self.assertIsNone(recent_prices(profile,[7.],[7]))
        self.assertIsNone(recent_prices(profile,[7.],[2],minimum=5))
        h=sample()
        h.update(single_clock_profile=profile,front_release_delays=[LAG])
        c=Costs(POSES,h)
        original=deepcopy(h)
        def estimate_with(duration):
            c.feedback=[("S1",duration)]
            x=propose(LATE,c,dict(OPT,adjust_live_services=True),"flexed",True)
            return next(v for v in x["estimates"] if v["widths"]==[3])
        fast,slow=estimate_with(4.),estimate_with(9.)
        self.assertEqual(fast["common_slow_s"],0.)
        self.assertEqual(fast["continuation_upper_s"],11.)
        self.assertEqual(slow["common_slow_s"],.75)
        self.assertEqual(slow["continuation_upper_s"],12.5)
        self.assertNotEqual(fast["gain_s"],slow["gain_s"])
        self.assertEqual(h,original)
        c.feedback=[("S2",9.)]
        self.assertFalse(propose(LATE,c,dict(OPT,adjust_live_services=True),"flexed",True)["estimates"])
        self.assertEqual(priced(h,consent=False,adjust_live_services=True)["why"],"no-scope")
