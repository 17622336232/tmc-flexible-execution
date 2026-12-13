import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest
from types import SimpleNamespace
from math import pi

from experiments.flexible_execution.timeline import Timeline
from experiments.task_attack.model import ModelClient
from research.flexed_v8.evidence import inspect_contract, Ledger, Photo, proposals
from research.flexed_v8.room_policy import select
from research.flexed_v8.reference import statements,programs
from research.flexed_v8 import native,baselines
from research.flexed_v8.referee import read, lines

CFG=read("config/flexed_v8_matched_01.json")
TASK=CFG["cases"][0]["instruction"]
OPTS=CFG["policy"]
PROFILE=dict(medium=[dict(key=str(i),block=str(i),duration=6.,n=i+1,ok=True) for i in range(4)],
             pair=[dict(ok=True,seconds=6.)]*2,archival_motion=dict(fail=0,successes=dict(median=.7)),
             captures=[.18,.13],motions={"左侧右侧":[1.]},latest_events=[],legacy_status={"complete":20,"failed":1})
REFERENCE=Path("outputs/flexed-v8/references")
PYTHON=Path(os.environ.get("FLEXED_PYTHON310",Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"))


def fact(n,i,v):
    return {"object_id":n,"facts":{"visible":v},"evidence_image_id":"onboard_%04d"%i}

def goal(n):
    return {"type":"move","goal":dict(x=0,y=0,z=0,yaw=n*pi/2)}


class Camera:
    def __init__(self):
        self.yaw=0
        self.captures=[]
        self.right=Event()
        self.scene=dict(catalog=dict(scene_conditions=dict(dynamic=False,state_version="s")))

    def snapshot(self):
        return dict(position=dict(x=0,y=0,z=0),yaw=self.yaw)

    def observe(self):
        self.captures.append(self.yaw)
        if self.yaw<0:
            self.right.set()
        return dict(**self.snapshot(),ros_stamp=monotonic(),data=("jpeg%d"%len(self.captures)).encode()),self.snapshot()

    def move(self,g):
        self.yaw=g["yaw"]
        return self.snapshot()


class Model:
    def __init__(self,cam,kind,work=True,early=False):
        self.cam=cam
        self.kind=kind
        self.calls=0
        self.wall_seconds=0.
        self.effort="medium"
        self.request_budget=SimpleNamespace(limit=6)
        self.dispatch_signal=None
        self.work=work
        self.early=early
        self.requests=[]

    def request(self,system,payload,images):
        self.calls+=1
        self.requests.append(payload)
        if self.calls>5:
            raise AssertionError("loop")
        if self.dispatch_signal:
            self.dispatch_signal.set()
        f,l,r=fact("椅子",1,False),fact("窗户",2,True),fact("电视",3,False)
        if self.kind=="typefly" and getattr(self,"inspect_stream",False):
            if self.calls==1:
                answer=dict(program="i('左侧:窗户');i('右侧:电视');s();",records=[f])
                self.preview_queue.put(json.dumps(answer,ensure_ascii=False))
                import time
                limit=monotonic()+1.
                while self.cam.yaw==0. and monotonic()<limit:
                    time.sleep(.001)
                assert self.cam.yaw>0
                return answer
            return dict(records=[l if self.calls==2 else r])
        if self.kind=="typefly" and self.calls==1:
            answer=dict(program="v('左侧');v('右侧');p('左侧:窗户|右侧:电视');s();",records=[f])
            self.preview_queue.put(json.dumps(answer,ensure_ascii=False))
            if not self.cam.right.wait(2):
                raise AssertionError("Streaming prefix was not dispatched")
            return answer
        if self.kind=="srdrone" and self.calls==1:
            return dict(records=[f],xml="<root BTCPP_format='4'><BehaviorTree ID='MainTree'><Sequence>"
                "<Visit name='左侧'/><Visit name='右侧'/><Probe name='左侧:窗户|右侧:电视'/><Submit/>"
                "</Sequence></BehaviorTree></root>")
        if self.kind in ("srdrone","typefly"):
            return dict(records=[l,r])
        if self.calls==1:
            return dict(records=[f],action=goal(1),work=[["窗户","左侧"],["电视","右侧"]] if self.work else [])
        if payload["current_image_id"]=="onboard_0002":
            if self.early and not self.cam.right.wait(2):
                raise AssertionError("Pending camera action was not executed")
            return dict(records=[l],action=goal(-1))
        assert any(q["image_id"]=="onboard_0002" for q in payload["recent_images"])
        if getattr(self,"compact",False):
            return dict(records=[l,r] if self.compact=="valid" else [r],action={"type":"submit"},
                        report=dict(outcome="accepted",include_verified=True))
        return dict(records=[l,r],action={"type":"submit"},report=dict(outcome="accepted",records=[f,l,r]))


class Integration(unittest.TestCase):
    def execute(self,name,early=False,work=True,profile=None):
        cam=Camera()
        model=Model(cam,name,work,early)
        with TemporaryDirectory() as d:
            p=Path(d)
            fn=baselines.run if name in ("srdrone","typefly") else native.run
            kw={} if fn is baselines.run else dict(history=profile or PROFILE,settings=OPTS)
            report,info=fn(cam,TASK,p,lambda *a,**kw:None,15 if fn is baselines.run else 300,
                           model=model,trace=Timeline(p/"timeline.jsonl"),method=name,**kw)
            self.assertEqual(report["outcome"],"accepted")
            self.assertEqual(cam.captures,[0,pi/2,-pi/2])
            return model,lines(p/"flex.jsonl"),lines(p/"baseline.jsonl")

    def test_native(self):
        model,events,_=self.execute("flexed")
        self.assertEqual(model.calls,2)
        self.assertIn("defer-unsent",[r["event"] for r in events])
        for name,work in [("common",True),("flexed",False)]:
            m,_,_=self.execute(name,work=work)
            self.assertEqual(m.calls,3)

    def test_early(self):
        m,e,_=self.execute("flexed",True,profile={**PROFILE,"pair":[]})
        self.assertEqual(m.calls,3)
        self.assertIn("pending-capture",[r["event"] for r in e])
        self.assertIn("already-arrived",[r["event"] for r in e])

    @unittest.skipUnless((REFERENCE/"minispec").is_dir() and PYTHON.is_file(),"pinned TypeFly runtime absent")
    def test_typefly(self):
        m,_,e=self.execute("typefly")
        self.assertEqual(m.calls,2)
        self.assertEqual(len([r for r in e if r["event"]=="stream-dispatch"]),2)

    @unittest.skipUnless((REFERENCE/"SRDrone").is_dir(),"pinned SRDrone runtime absent")
    def test_srdrone(self):
        m,_,e=self.execute("srdrone")
        self.assertEqual(m.calls,2)
        self.assertTrue(e[-1]["local_valid"])

    def test_reference_needs_complete_evidence(self):
        for mode,expected in (("valid","accepted"),("missing","incomplete")):
            with TemporaryDirectory() as d:
                cam=Camera()
                model=Model(cam,"flexed")
                model.compact=mode
                report,_=native.run(cam,TASK,Path(d),lambda *a,**kw:None,300,model=model,
                           trace=Timeline(Path(d)/"timeline.jsonl"),history=PROFILE,
                           method="flexed",settings={**OPTS,"compact":True})
                self.assertEqual(report["outcome"],expected)

    @unittest.skipUnless((REFERENCE/"minispec").is_dir() and PYTHON.is_file(),"pinned TypeFly runtime absent")
    def test_high_level_skill_streams_initial_motion(self):
        cam=Camera()
        model=Model(cam,"typefly")
        model.inspect_stream=True
        with TemporaryDirectory() as d:
            baselines.run(cam,TASK,Path(d),None,15,model=model,
                        trace=Timeline(Path(d)/"timeline.jsonl"),method="typefly")
            self.assertEqual(cam.captures,[0,pi/2,-pi/2])
            self.assertEqual(model.calls,3)

    def test_json_stream(self):
        j=json.dumps({"program":"v('左侧');?_1==True{v('右侧');}s();"})
        self.assertEqual(programs(j),statements(json.loads(j)["program"],True))
        self.assertEqual(programs('{"program":"v(\'正面\')'),[])
        self.assertEqual(programs('{"program":"v(\'正面\');?_1==True{g(\'右侧\');'),["v('正面');"])

    def test_effort(self):
        with self.assertRaises(ValueError):
            ModelClient(effort="medium")
        with self.assertRaises(ValueError):
            ModelClient(effort="medium",experiment="flexed-v8-simulation")
        with self.assertRaises(ValueError):
            ModelClient(effort="max",experiment="flexed-v8-simulation")


class Binding(unittest.TestCase):
    def test_no_false_authority(self):
        req=TASK.replace("也看看右侧照片里有没有电视","如果左侧有窗户，再检查右侧照片里有没有电视")
        c=inspect_contract(req)
        q=c.work[2]
        self.assertTrue(q.permits("photo",{}))
        self.assertFalse(q.permits("read",{}))
        self.assertFalse(q.permits("report",{"窗户":False}))
        self.assertFalse(q.permits("photo",{"窗户":False}))
        self.assertFalse(proposals({"work":[["电视","右侧"]]},c))
        proposed=proposals({"work":[["电视","右侧","窗户",True]]},c)
        self.assertEqual(proposed,(q,))
        state=Ledger(c,"s")
        b=state.bind([Photo("onboard_0001","左侧","1",1,"s"),
                      Photo("onboard_0002","右侧","2",1,"s")],2,"s")
        items=[fact("窗户",1,True),fact("电视",2,True)]
        self.assertEqual(state.accept(b,{"records":items},3,"s"),["窗户"])
        later=state.bind([state.photos["onboard_0002"]],4,"s")
        self.assertEqual(state.accept(later,{"records":items},5,"s"),["电视"])
        self.assertFalse(state.accept(later,{"records":items},6,"t"))
        self.assertFalse(state.facts)

    def test_hold(self):
        c=inspect_contract(TASK)
        q=Ledger(c,"s")
        q.facts={"椅子":False}
        q.offers=set(c.work)
        self.assertEqual(select(q,"左侧",PROFILE,{},dict(remaining=10,sends=3,images=2),OPTS)["selected"],"wait")
        self.assertEqual(select(q,"左侧",PROFILE,{},dict(remaining=300,sends=3,images=2,elapsed=12),OPTS)["selected"],"wait")

    def test_source(self):
        c=inspect_contract(TASK)
        for key,arg in [("quality",False),("subjects",("台灯",)),("expires",2),("source","unknown")]:
            q=Ledger(c,"s")
            b=q.bind([Photo("onboard_0001","左侧","1",1,"s",**{key:arg})],2,"s")
            self.assertEqual(q.accept(b,dict(records=[fact("窗户",1,False)]),3,"s"),[])
        q=Ledger(c,"s")
        b=q.bind([Photo("onboard_0001","左侧","1",1,"s")],2,"s")
        q.accept(b,dict(records=[fact("窗户",1,False),fact("窗户",1,True)]),3,"s")
        self.assertIn("窗户",q.conflict)
        self.assertFalse(q.facts)
        self.assertIsNone(q.bind([Photo("onboard_0001","左侧","2",1,"s")],4,"s"))
