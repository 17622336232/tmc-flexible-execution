"""No transports. Test end-to-end actions and the after-reply resource state."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import monotonic
import unittest
from unittest.mock import patch

from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Costs,Ledger,State
from research.flexed_v8.recourse import eligible,paths,capacity,decide,price_route,timing
from research.flexed_v8.referee import read,lines
from test_flexed_v8_mobile import (SITES,WORK,MAP,Flight,Replies,SOURCE,CFG,record,
                                    control,Timeline)

OPT=read("config/flexed_v8_mobile_06.json")["policy"]
LEGAL=dict(WORK,on_record="local_detail",on_finish="return_verified",on_owed="on_return")
RAW=b"measured frame"
OBS=dict(exposure="raw_2",epoch="v",key="S3",data=RAW,sha256=sha256(RAW).hexdigest())
STATE=State(SITES,{"S1":True,"S2":False},"S3",0.,500.,6,3,150.)
GROUPS=[dict(block="run%d"%i,role=k,duration=5.0,n=3,status="complete")
        for i in range(6) for k in ("S","D")]


class Authorization(unittest.TestCase):
    def setUp(self):
        self.ledger=Ledger(SITES,"v")
        self.ledger.offer=SITES
        for i,k in enumerate(SITES[:2]):
            src="p"+k
            self.ledger.accept(dict(records=[record(k,k=="S1",src)]),
                   {src:dict(epoch="v",key=k,sha256="a",received=i+1)},i+2)
        self.author=Intention().update(SITES,dict(work=LEGAL),{},False)
        self.reply=dict(action=dict(type="move",goal="D1"))

    def test_only_older_debt_new_survey_and_real_authority(self):
        def ok(prior=self.author,after=self.author,held=OBS,goal="D1",reply=self.reply,opening={"S1":True}):
            return eligible(prior,after,opening,self.ledger,goal,"S2",(held,{}),reply)
        self.assertTrue(ok())
        cancelled=self.author.update(SITES,dict(work=dict(LEGAL,on_owed="cancel")),self.ledger.facts,False)
        self.assertFalse(cancelled.on_owed)
        self.assertFalse(ok(prior=cancelled))
        self.assertFalse(ok(after=cancelled))
        self.assertFalse(ok(opening={}))
        self.assertFalse(ok(opening={"S1":True,"D1":"read"}))
        self.assertFalse(ok(goal="D2"))
        self.assertFalse(ok(reply=dict(action=dict(type="observe"))))
        self.assertFalse(ok(reply=dict(self.reply,report=dict(outcome="incomplete"))))
        for bad in (dict(key="S2"),dict(epoch="bad"),dict(data=b"bad"),dict(exposure=None)):
            self.assertFalse(ok(held=dict(OBS,**bad)))
        self.ledger.conflict.add("S1")
        self.assertFalse(ok())

    def test_new_question_not_already_reserved(self):
        proof=capacity(STATE,"D1",OPT)
        self.assertTrue(proof["ok"])
        self.assertEqual(proof["branches"],2)
        # S3, conditional D3, D1, one unsatisfactory view and final check.
        self.assertEqual(proof["sends"],5)
        self.assertFalse(capacity(replace(STATE,sends=4),"D1",OPT)["ok"])
        self.assertFalse(capacity(replace(STATE,remaining=proof["seconds"]-.001),"D1",OPT)["ok"])
        self.assertFalse(capacity(replace(STATE,motion_left=proof["motion"]-.001),"D1",OPT)["ok"])
        self.assertFalse(capacity(replace(STATE,shutter=False),"D1",OPT)["ok"])
        self.assertFalse(capacity(STATE,"D3",OPT)["ok"])
        self.assertFalse(capacity(replace(STATE,at="S1"),"D1",OPT)["ok"])
        self.assertEqual([(a,b) for a,b,_ in paths(STATE)],[(("S3",),("D1",)),(("S3",),("D3","D1"))])

    def test_support_and_rare_failures(self):
        no=Costs(MAP,SOURCE)
        self.assertIsNone(timing(no,3,4))
        self.assertEqual(decide(STATE,"D1",no,OPT,"flexed")["selected"],"follow")
        self.assertEqual(decide(STATE,"D1",no,OPT,"without-history")["selected"],"later")
        with_failure=GROUPS+[dict(block="run4",role="S",duration=45,n=3,status="timeout")]
        costs=Costs(MAP,dict(SOURCE,mobile=with_failure))
        self.assertAlmostEqual(timing(costs,3,4)["timeout"]["S"],1/7)
        self.assertEqual(timing(costs,3,4,exclude="run4")["timeout"]["S"],0)
        self.assertEqual(decide(STATE,"D1",costs,OPT,"flexed")["selected"],"follow")
        self.assertGreater(decide(STATE,"D1",costs,OPT,"flexed")["risk_delta"],0.)
        self.assertEqual(decide(STATE,"D1",costs,dict(OPT,compute_ms=.00001),"flexed")["selected"],"follow")
        # Give the direct reference its legitimate free read in the joint case.
        p=next(paths(STATE))
        t,m,q=price_route(STATE,"D1",costs,OPT,p,(5,5),"joint")
        self.assertEqual(q,{"S":1,"D":1})  # new D1 and the final confirmation at H
        self.assertGreater(m,0)
        self.assertGreater(t,m)


class RevisitRequest(Replies):
    def __init__(self,cancel=False,authority=True):
        super().__init__("without-history")
        self.cancel=cancel
        self.authority=authority

    def request(self,prompt,data,images):
        r=super().request(prompt,data,images)
        if self.calls==1:
            r["work"]=LEGAL if self.authority else WORK
        if self.calls==2:
            r["action"]=dict(type="record")
        if self.calls==3:
            r["action"]=dict(type="move",goal="D1")
            if self.cancel:
                r["work"]=dict(LEGAL,on_owed="cancel")
        return r


class ClosedLoop(unittest.TestCase):
    def trial(self,method,cancel=False,authority=True):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            machine=Flight(root/"flight")
            cfg=dict(CFG,policy=dict(OPT,compute_ms=115))
            bot=control.RowRobot(machine,SOURCE,cfg,root)
            model=RevisitRequest(cancel,authority)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="Closed-loop test")):
                report,stats=control.run(bot,cfg["instruction"],root,lambda *args,**kw:None,
                    540,model=model,trace=Timeline(root/"timeline.jsonl"),method=method,
                    settings=cfg,started=monotonic())
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(len(report["records"]),4)
            self.assertEqual(stats["calls"],5)
            self.assertTrue(bot.ledger.permits("H"))
            self.assertFalse(bot.ledger.violations)
            return machine.route,lines(root/"scheduler.jsonl")

    def test_real_loop_honors_a_later_release_and_a_cancel(self):
        route,events=self.trial("without-history")
        self.assertEqual(route,["S1","S2","S3","D1","H"])
        item=next(e for e in events if e["event"]=="arrival-choice")
        self.assertEqual(item["pending"],["S3","D1"])
        self.assertEqual(item["selected"],"later")
        self.assertEqual(item["exposure"],next(e for e in events if e["event"]=="adopt-exposure"
                                              and e["site"]=="S3")["exposure"])
        for m,c,a in (("without-history",True,True),("without-history",False,False),("prefetch",False,True)):
            ref,logs=self.trial(m,c,a)
            self.assertEqual(ref,["S1","S2","S3","D1","S3","H"])
            self.assertFalse(any(e["event"]=="postponed" for e in logs))
class Witness(unittest.TestCase):
    def test_serial_contingency_bounds(self):
        from scripts.flexed_v8_mobile_recourse import boundaries
        v=boundaries(OPT)
        self.assertGreater(v["checks"],600)
        self.assertEqual((v["false_accept"],v["false_reject"]),(0,0))
        self.assertGreater(v["per_item_false_accept"],0)

    def test_dynamic_decisions_and_revocation(self):
        from math import pi
        goals={k+str(i):dict(x=2*i-7,y=y,z=z,yaw=pi/2) for i in range(1,7)
               for k,y,z in (("S",-.42,1.2),("D",.55,1.05))}
        goals["H"]=MAP["H"]
        seq=tuple(k for k in goals if k.startswith("S"))
        costs=Costs(goals,dict(SOURCE,leg_span=4.5,mobile=GROUPS))
        ready=State(seq,dict(S1=True,S2=False,S3=False),"S4",0.,680.,10,3,220.,verified_finish=True)
        opt=dict(OPT,compute_ms=120)
        a=decide(ready,"D1",costs,opt,"flexed")
        self.assertEqual(a["selected"],"later")
        self.assertGreater(a["gain_s"],.25)
        end=replace(ready,at="S6",facts=dict(ready.facts,S4=False,S5=False))
        self.assertEqual(decide(end,"D1",costs,opt,"flexed")["selected"],"follow")
        self.assertEqual(decide(replace(ready,sends=2),"D1",costs,opt,"flexed")["selected"],"follow")
        self.assertEqual(decide(replace(ready,sends=2),"D1",costs,opt,"without-history")["selected"],"follow")
        slow=[dict(r,duration=33.) for r in GROUPS]
        self.assertEqual(decide(ready,"D1",Costs(goals,dict(SOURCE,mobile=slow,leg_span=4.5)),opt,
                                "flexed")["selected"],"follow")
class FreshInstruction(Replies):
    def __init__(self,mode):
        super().__init__("without-history")
        self.mode=mode

    def request(self,prompt,data,images):
        entered=monotonic()
        r=super().request(prompt,data,images)
        now=monotonic()
        # A stale or detached interval is never copied to the current image.
        self.last_experiment_clock=(self.calls,entered,now)
        if self.calls==1:
            r["work"]=WORK if self.mode=="no-advance-grant" else LEGAL
        elif self.calls==2:
            r["action"]=dict(type="move",goal="D1")
            if self.mode=="revoke":
                r["work"]=dict(LEGAL,on_owed="cancel")
            if self.mode=="urgent":
                r["action"]["immediate"]=True
            if self.mode=="no-advance-grant":
                r["work"]=LEGAL
            if self.mode=="bad-clock":
                self.last_experiment_clock=(self.calls-1,entered,now)
        return r


class FreshConsent(unittest.TestCase):
    def test_no_move_deferred_without_continuous_permission(self):
        for kind in ("authorized","revoke","urgent","no-advance-grant","bad-clock"):
            with self.subTest(mode=kind),TemporaryDirectory() as tmp:
                p=Path(tmp)
                machine=Flight(p/"flight")
                cfg=dict(CFG,policy=dict(OPT,compute_ms=115,dispatch_clock=True,packet_routing=True))
                bot=control.RowRobot(machine,SOURCE,cfg,p)
                model=FreshInstruction(kind)
                with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="fixture")):
                    report,_=control.run(bot,cfg["instruction"],p,lambda *args,**kw:None,540,model=model,
                        trace=Timeline(p/"timeline.jsonl"),method="without-history",settings=cfg,started=monotonic())
                self.assertEqual(report["outcome"],"accepted")
                events=lines(p/"scheduler.jsonl")
                postponed=any(e["event"]=="postponed" and e["step"]==2 for e in events)
                self.assertEqual(postponed,kind in ("authorized","bad-clock"))
                self.assertEqual(machine.route[2],"S3" if postponed else "D1")
                clock=next(e for e in events if e["event"]=="receipt" and e["call"]==2)["feedback_s"]
                self.assertEqual(clock is None,kind=="bad-clock")
                self.assertFalse(bot.ledger.violations)
