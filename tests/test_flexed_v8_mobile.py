"""No-service experiments. Scripted replies are deliberately kept out of online scores."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import monotonic,sleep
from unittest.mock import patch
import os
import unittest

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8.mobile import (Costs, Ledger, State, certificate, field, histories,
                                        proposal, select, shell)
from research.flexed_v8.mobile_referee import single_record
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.referee import read,lines

CFG=read("config/flexed_v8_mobile_01.json")
SITES=("S1","S2","S3")
OPT={**CFG["policy"],"compute_ms":150}
MAP={prefix+str(i):dict(x=float(2*i-4),y=y,z=1.2,yaw=1.57) for i in range(1,4)
     for prefix,y in (("S",-.4),("D",.5))}
MAP["H"]=dict(x=-6.,y=-3.,z=1.2,yaw=.74)
WORK=dict(sweep=list(SITES),detail_if="cracked",finish="H")
SOURCE=dict(legs=[dict(meters=x,seconds=x+1.7,returning=False) for x in (1.,2.,2.,2.,4.)]+[
                 dict(meters=8.,seconds=11.4,returning=True)],photos=[.3]*4,
            service=[dict(key=str(i),block=str(i//3),duration=6.,n=i%3+2,phase="continuation",ok=True)
                     for i in range(24)],triggers=dict(positive=47,negative=70,timeout=26),entry_outage=.04)
REFERENCE=Path("outputs/flexed-v8/references")
PYTHON=Path(os.environ.get("FLEXED_PYTHON310",Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"))


def record(k,v,pic="onboard_0001"):
    return dict(object_id=shell(k),facts={field(k):v},evidence_image_id=pic)


def meta(k,received):
    return dict(key=k,epoch="v",sha256="x",received=received)


class Schedule(unittest.TestCase):
    def setUp(self):
        self.cost=Costs(MAP,SOURCE)
        self.state=State(SITES,{},"S1",.01,538.,8,2,155.)

    def test_accept_only_priced_legal_work(self):
        self.assertEqual(proposal(WORK,SITES),SITES)
        for wrong in (None,{},dict(WORK,sweep=["S1"]*3),dict(WORK,detail_if="always")):
            self.assertFalse(proposal(wrong,SITES))
        for k in ("D1","D2","H","S1","other"):
            self.assertFalse(certificate(self.state,k,self.cost,OPT)["ok"])
        self.assertTrue(certificate(self.state,"S2",self.cost,OPT)["ok"])
        self.assertIn(select(self.state,self.cost,OPT)["selected"],("defer","backtrack"))

    def test_joint_conflict(self):
        # One available recovery allowance. Different outstanding cabinets
        # cannot each use all the remaining sends or flight time.
        x=State(SITES,{},"S1",.1,538.,6,2,155.)
        self.assertFalse(certificate(x,"S2",self.cost,OPT)["ok"])
        self.assertEqual(select(x,self.cost,OPT)["selected"],"wait")
        for j in SITES:
            pair=tuple(v for v in SITES if v!=j)
            small=State(pair,{},pair[0],.1,538.,6,2,155.)
            self.assertTrue(certificate(small,pair[1],self.cost,OPT)["ok"])

    def test_no_future(self):
        s=State(SITES,{},"S1",6.1,538.,8,2,155.)
        self.assertFalse(histories(s,self.cost,OPT))
        self.assertEqual(select(s,self.cost,OPT)["selected"],"wait")
        fast=Costs(MAP,{**SOURCE,"service":[dict(v,duration=.08) for v in SOURCE["service"]]})
        self.assertEqual(select(self.state,fast,OPT)["selected"],"wait")

    def test_permission_and_unresolved(self):
        l=Ledger(SITES,"v")
        self.assertFalse(l.permits("H"))
        self.assertFalse(l.permits("D1"))
        l.accept(dict(records=[record("S1",True),record("D1","EQ-52","pic")]),
                 {"onboard_0001":meta("S1",1),"pic":meta("D1",1.5)},2)
        self.assertTrue(l.permits("D1"))
        self.assertNotIn("D1",l.facts)
        self.assertFalse(l.permits("D2"))
        self.assertTrue(l.violations)
        l.accept(dict(records=[record("D1","EQ-52","pic")]),{"pic":meta("D1",1.5)},3)
        self.assertNotIn("D1",l.facts)
        l.accept(dict(records=[record("D1","EQ-52","pic")]),{"pic":meta("D1",3.5)},4)
        self.assertEqual(l.facts["D1"],"EQ-52")
        self.assertFalse(l.permits("H"))
        l.accept(dict(records=[record("S1",False)]),{"onboard_0001":meta("S1",3)},5)
        self.assertTrue(l.conflict)
        self.assertFalse(l.permits("D1"))

    def test_single_source(self):
        r=record("S1",True)
        self.assertTrue(single_record(r,SITES))
        r["facts"]["asset_id"]="EQ-52"
        self.assertIsNone(single_record(r,SITES))


class Flight:
    def __init__(self,p):
        self.root=p
        p.mkdir()
        self.epoch="v"
        self.goals=MAP
        self.active="H"
        self.motion=0.
        self.until=monotonic()+540
        self.frames={}
        self.geometry={}
        self.platform=SimpleNamespace(adapter=self,evidence_scene_epoch=lambda:"v",check_goal=lambda g:True)
        self.route=[]

    def snapshot(self):
        v=MAP[self.active]
        return dict(position={k:v[k] for k in "xyz"},yaw=v["yaw"])

    def move(self,k,*,single=False):
        self.active=k
        self.route.append(k)

    def photograph(self):
        number="raw_"+str(len(self.frames))
        b=number.encode()
        (self.root/(number+".jpg")).write_bytes(b)
        self.frames[number]=dict(key=self.active,epoch="v",ros_stamp=monotonic(),camera_begin=monotonic(),
            received=monotonic(),sha256=sha256(b).hexdigest(),**self.snapshot())
        self.geometry[number]=self.snapshot()
        return number


class Replies:
    def __init__(self,method):
        self.method=method
        self.dispatch_signal=None
        self.preview_queue=None
        self.calls=0
        self.wall_seconds=0.
        self.request_budget=SimpleNamespace(limit=10)

    def request(self,prompt,data,images):
        self.calls+=1
        if self.calls>9:
            raise AssertionError("Unexpected extra inference")
        if self.dispatch_signal:
            self.dispatch_signal.set()
            sleep(.075)
        if self.calls==1:
            if self.method=="typefly":
                script="_1=i('S1');?_1==True{i('D1');}i('S2');i('S3');g('H');s();"
                self.preview_queue.put('{"program":"'+script+'"}')
                sleep(.08)
                return dict(program=script)
            if self.method=="srdrone":
                return dict(xml="""<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence>
                    <Inspect name='S1'/><Fallback><Inverter><Visible name='S1'/></Inverter>
                    <Inspect name='D1'/></Fallback><Inspect name='S2'/><Inspect name='S3'/>
                    <Goto name='H'/><Submit/></Sequence></BehaviorTree></root>""")
            return dict(work=WORK,action=dict(type="move",goal="S1"))
        k=data["geometry"]["station"]
        src=data["current_image_id"]
        val="EQ-52" if k=="D1" else k=="S1"
        reply=dict(records=[record(k,val,src)])
        if self.method in ("typefly","srdrone"):
            return reply
        done={key for row in data["records"] for key,_ in control_fields(row)}
        done.add(k)
        remaining=[v for v in ("S1","D1","S2","S3") if v not in done]
        if k=="S2" and "S3" in remaining:
            remaining=["S3"]
        if not remaining:
            reply.update(report=dict(outcome="accepted",include_verified=True))
        reply.update(action=dict(type="move",goal=remaining[0] if remaining else "H"))
        return reply


def control_fields(r):
    from research.flexed_v8.mobile import fields_in
    return fields_in(r,SITES)


class Loop(unittest.TestCase):
    def trial(self,method):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            flight=Flight(root/"raw")
            bot=control.RowRobot(flight,SOURCE,CFG,root)
            model=Replies(method)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="Scripted test")):
                out,stats=control.run(bot,CFG["instruction"],root,lambda *a,**k:None,540,model=model,
                    trace=Timeline(root/"timeline.jsonl"),method=method,
                    settings=dict(CFG,policy=OPT),started=monotonic())
            self.assertEqual(out["outcome"],"accepted")
            self.assertEqual(len(out["records"]),4)
            self.assertEqual(flight.route[-1],"H")
            self.assertFalse(bot.ledger.violations)
            self.assertEqual(stats["calls"],5)
            return flight.route,lines(root/"scheduler.jsonl")

    def test_matched_controller(self):
        route,_=self.trial("common")
        self.assertEqual(route,["S1","D1","S2","S3","H"])
        route,events=self.trial("flexed")
        self.assertTrue(any(v["event"]=="advance" for v in events))
        self.assertTrue(any(v["event"]=="adopt-exposure" for v in events))
        self.assertTrue(any(v["event"]=="postponed" for v in events))
        self.assertEqual(route,["S1","S2","S3","D1","H"])

    @unittest.skipUnless((REFERENCE/"minispec").exists() and PYTHON.exists(),"Pinned TypeFly runtime absent")
    def test_typefly(self):
        route,_=self.trial("typefly")
        self.assertEqual(route,["S1","D1","S2","S3","H"])

    @unittest.skipUnless((REFERENCE/"SRDrone").exists(),"Pinned SRDrone runtime absent")
    def test_srdrone(self):
        route,_=self.trial("srdrone")
        self.assertEqual(route,["S1","D1","S2","S3","H"])
class Stop(unittest.TestCase):
    def test_no_new_command_after_failed_goal(self):
        from research.flexed_v8.arrival import reconcile, NEAR_STOP
        pose=dict(mode="gazebo",flight_mode="HOVERING",connected=True,planning_ready=True,
                  planning_request_pending=False,position=dict(x=-2.001,y=-.40,z=1.2),yaw=1.57)
        goal=MAP["S1"]
        log=[]
        simulator=SimpleNamespace(adapter=SimpleNamespace(snapshot=lambda:pose),
                      check_goal=lambda g:log.append(g),evidence_scene_epoch=lambda:"v",
                      wait_motion=lambda g,timeout:pose)
        self.assertRaises(RuntimeError,reconcile,simulator,goal,RuntimeError("obstacle"),"v")
        self.assertRaises(RuntimeError,reconcile,simulator,MAP["S2"],RuntimeError(NEAR_STOP),"v")
        self.assertRaises(RuntimeError,reconcile,simulator,goal,RuntimeError(NEAR_STOP),"new")
        for key,v in (("planning_ready",False),("mode","real"),("connected",False),
                      ("flight_mode","FLYING"),("planning_request_pending",True)):
            old=pose[key]
            pose[key]=v
            self.assertRaises(RuntimeError,reconcile,simulator,goal,RuntimeError(NEAR_STOP),"v")
            pose[key]=old
        self.assertEqual(log,[])
        self.assertEqual(reconcile(simulator,goal,RuntimeError(NEAR_STOP),"v"),pose)
        self.assertEqual(log,[goal])
class Retest(unittest.TestCase):
    def test_released_detail_does_not_erase_a_complete_plan(self):
        l=Ledger(SITES,"v")
        extra=dict(WORK,sweep=["S2","S1","D1","S3"])
        l.accept(dict(work=extra),{},1)
        self.assertEqual(l.offer,())
        l.accept(dict(records=[record("S1",True)]),{"onboard_0001":meta("S1",1)},2)
        l.accept(dict(work=extra),{},3)
        self.assertEqual(l.offer,("S2","S1","S3"))
        self.assertIn("D1",[x.name for x in l.outstanding])
        for sweep in (["S1","S2","D1"],["S1","S2","S3","D2"],["D1","S2","S2","S1","S3"]):
            l.accept(dict(work=dict(WORK,sweep=sweep)),{},4)
            self.assertFalse(l.offer)

    def test_small_sample_mass(self):
        for size in range(4,10):
            state=State(SITES,{},"S3",.01,510,6,4,130)
            rows=[dict(key=str(i),n=4,block=str(i//2),ok=True,phase="continuation",duration=i+2.)
                  for i in range(size)]
            q=histories(state,Costs(MAP,dict(SOURCE,service=rows)),dict(OPT,fractional_mass=True))
            for name in ("fast-positive","slow-positive"):
                mass=sum(r.weight for r in q[name])
                self.assertAlmostEqual(mass,size)
                self.assertAlmostEqual(sum(r.weight for r in q[name] if r.outcome[0])/mass,73/143)

    def test_debt_order_matches_after_next_read(self):
        from research.flexed_v8.mobile import future
        s=State(SITES,{"S1":True,"S2":True},"S3",0.,500,6,3,135.)
        path=future(s,Costs(MAP,SOURCE),"D2","defer",5.,True,options=dict(suffix_consistent=True))[2]
        self.assertEqual(path,["D2","D3","D1"])

    def test_intermediate_never_an_unreleased_detail_or_an_obstacle(self):
        from research.flexed_v8.arrival import via_observed
        current=[MAP["S3"]]
        stops=[]
        def check(p):
            if abs(p["x"]-current[0]["x"])>2.1:
                exc=ValueError("outside")
                exc.code="goal_unobserved"
                exc.evidence={"map_query_reason":"not_known_free"}
                raise exc
        def step(k,p):
            stops.append(k)
            current[0]=p
            return p
        via_observed(current[0],MAP["D1"],MAP,check,step,lambda *a,**kw:None)
        self.assertEqual(stops,["via-S2"])
        def obstacle(p):
            raise ValueError("not free")
        self.assertRaises(ValueError,via_observed,MAP["S3"],MAP["D1"],MAP,obstacle,step,print)
        self.assertEqual(stops,["via-S2"])
class RecordReplies(Replies):
    def request(self,prompt,data,images):
        r=super().request(prompt,data,images)
        if self.calls==2:
            r["action"]=dict(type="record")
        return r


class Capture(unittest.TestCase):
    def test_only_record_retains_held_first_exposure(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            flight=Flight(root/"raw")
            robot=control.RowRobot(flight,SOURCE,CFG,root)
            flags=dict(OPT,fractional_mass=True,suffix_consistent=True,overlap_known=True)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="Scripted test")):
                output,stats=control.run(robot,CFG["instruction"],root,lambda *a,**k:None,540,
                    model=RecordReplies("flexed"),trace=Timeline(root/"timeline.jsonl"),method="flexed",
                    settings=dict(CFG,policy=flags),started=monotonic())
            self.assertEqual(output["outcome"],"accepted")
            s2=[row for row in output["records"] if row["object_id"]=="S2"][0]
            self.assertEqual([v["key"] for v in flight.frames.values()].count("S2"),1)
            photo=read(root/(s2["evidence_image_id"]+".json"))
            held=next(v for v in lines(root/"scheduler.jsonl") if v["event"]=="retain-on-record")
            self.assertEqual(photo["exposure"],held["exposure"])
            self.assertLess(photo["received"],held["t"])
            self.assertEqual(stats["calls"],5)
class CommittedReplies(Replies):
    def request(self,prompt,data,images):
        q=super().request(prompt,data,images)
        if self.calls==1:
            q["work"]=dict(WORK,on_record="local_detail",on_finish="return_verified")
        elif self.calls==2:
            q["action"]=dict(type="record")
        elif self.calls==4:
            q["work"]=dict(WORK,sweep=["S3"])
        elif self.calls==5:
            q.pop("report",None)
            q["action"]=dict(type="record")
        return q


class Continuation(unittest.TestCase):
    def test_authorized_record_then_close_with_bound_evidence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            flight=Flight(root/"raw")
            cfg=dict(CFG,policy=dict(OPT,unique_closeup=True,standing_offer=True,reconcile_updates=True))
            bot=control.RowRobot(flight,SOURCE,cfg,root)
            with patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="Scripted test")):
                out,stats=control.run(bot,cfg["instruction"],root,lambda *a,**k:None,540,
                    model=CommittedReplies("common"),trace=Timeline(root/"timeline.jsonl"),method="common",
                    settings=cfg,started=monotonic())
            self.assertEqual(out["outcome"],"accepted")
            self.assertEqual(len(out["records"]),4)
            self.assertEqual(stats["calls"],5)
            self.assertEqual(flight.route,["S1","D1","S2","S3","H"])
            events=[q["event"] for q in lines(root/"scheduler.jsonl")]
            self.assertEqual(events.count("authorized-release"),1)
            self.assertEqual(events.count("standing-finish"),1)
            self.assertTrue(bot.intent.on_finish)
            self.assertEqual(bot.intent.order,SITES)
