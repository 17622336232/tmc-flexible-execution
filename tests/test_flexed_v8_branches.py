"""Deterministic original-loop exercises. The scripted replies are not natural trials."""
import json
from dataclasses import replace
from pathlib import Path
from math import pi
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from itertools import product

from experiments.flexible_execution.timeline import Timeline
from research.flexed_v8 import native
from research.flexed_v8.branches import discover_branch,simulate,witness,Durations
from research.flexed_v8.evidence import inspect_contract,Ledger,Photo,HEADINGS,heading
from research.flexed_v8.proof import common_prefix
from research.flexed_v8.referee import lines,read
from research.flexed_v8.room_policy import select,observed_background

CFG=read("config/flexed_v8_competing.json")
OPTS=CFG["policy"]
STATE=dict(remaining=290,sends=5,images=2,elapsed=0.)
def scene(wanted):
    return CFG["cases"][0 if wanted else 1]["instruction"]

def prefix(wanted):
    contract=inspect_contract(scene(wanted))
    ledger=Ledger(contract,"s")
    ledger.facts={contract.work[0].name:False}
    ledger.offers=set(contract.work)
    return ledger

def history():
    # Hypothetical prior returns and physical times, not current outcomes.
    return dict(medium=[dict(key=str(i),block=str(i//2),duration=5.,n=2,ok=True) for i in range(8)],
        medium_events=[dict(block=str(i//2),key=str(i),answers={"椅子":False},
                             views={"椅子":"正面"},seconds=5.) for i in range(8)],
        latest_events=[],legacy_status=dict(complete=30,failed=1),
        archival_motion=dict(successes=dict(median=1.),fail=0),pair=[],captures=[.2]*4,
        motions={"正面左侧":[1.4],"正面右侧":[3.5],"左侧右侧":[3.0],"右侧左侧":[.5]})

class BranchMechanism(unittest.TestCase):
    def test_discovery(self):
        s=prefix(True)
        self.assertIsNotNone(discover_branch(s,"正面"))
        s.offers.remove(s.contract.work[-1])
        self.assertIsNone(discover_branch(s,"正面"))
        s=prefix(True)
        s.photos["older"]=Photo("older","左侧","abc",1.,"s")
        self.assertIsNone(discover_branch(s,"正面"))
        s=prefix(False)
        s.conflict.add("沙发")
        self.assertIsNone(discover_branch(s,"正面"))

    def test_revealed_costs_only(self):
        h=history()
        h["view_costs"]={"visible":{"moves":{"正面右侧":[.3]*4},"revisits":{},"captures":[.2]*4}}
        q=prefix(False)
        self.assertIs(observed_background(h,q,OPTS),h)
        q.photos["now"]=Photo("now","正面","other",2.,"s")
        self.assertIs(observed_background(h,q,OPTS),h)
        q.photos["now"]=Photo("now","正面","visible",2.,"s")
        self.assertEqual(observed_background(h,q,OPTS)["motions"]["正面右侧"],[.3]*4)
        self.assertEqual(h["motions"]["正面右侧"],[3.5])

    def test_cost_and_gates(self):
        q=prefix(True)
        for wanted,expected in [(True,"G"),(False,"P")]:
            c=select(prefix(wanted),"正面",history(),{},STATE,OPTS)
            self.assertEqual(c["branch_order"],expected)
        for state in (dict(STATE,sends=3),dict(STATE,remaining=280),dict(STATE,elapsed=6.)):
            self.assertEqual(select(q,"正面",history(),{},state,OPTS)["selected"],"wait")
        h=history()
        h["medium_events"]=[]
        self.assertEqual(select(q,"正面",h,{},STATE,OPTS)["why"],"no-support")
        branch=discover_branch(q,"正面")
        for mode,key in [("P","allow_optional"),("G","allow_required")]:
            v=replace(branch,**{key:False})
            self.assertFalse(witness(v,mode,STATE,OPTS,float("inf"))["admitted"])

    def test_no_hindsight_return_and_terminal_budget(self):
        b=discover_branch(prefix(True),"正面")
        motion={a+d:abs(HEADINGS[a]-HEADINGS[d]) for a,d in product(HEADINGS,repeat=2)}
        times=Durations(motion,.20,4.,.05,{})
        for mode in ("W","P","G"):
            paths=[]
            for outcome,t in product(("Y","N","?Y","?N"),(.1,1.,1.1,4.,8.)):
                c,end,obs=simulate(b,mode,outcome,t,times)
                paths.append((obs,[(a,k,n) for a,_,k,n in c.spans]))
                for a,_,k,n in c.spans:
                    if k=="model" and n==b.optional:
                        self.assertTrue(outcome.endswith("Y"))
                        self.assertGreaterEqual(a,obs[-1][0])
                if outcome.startswith("?"):
                    self.assertEqual(len(obs),2)
                self.assertLessEqual(sum(k=="model" for _,_,k,_ in c.spans),4)
            self.assertTrue(common_prefix(paths))
        for mode,expected in [("W",3),("P",3),("G",4)]:
            c,_,_=simulate(b,mode,"Y",4.,times)
            self.assertEqual(sum(k=="model" for _,_,k,_ in c.spans),expected)

class Stand:
    def __init__(self):
        self.yaw=0.
        self.moves=[]
        self.shots=[]
        self.exposed=Event()
        self.scene=dict(catalog=dict(scene_conditions=dict(dynamic=False,state_version="s")))
    def snapshot(self):
        return dict(position=dict(x=0.,y=0.,z=0.),yaw=self.yaw)
    def move(self,goal):
        self.yaw=goal["yaw"]
        self.moves.append(heading(self.yaw,0.))
        return self.snapshot()
    def observe(self):
        view=heading(self.yaw,0.)
        self.shots.append(view)
        if view!="正面":
            self.exposed.set()
        return dict(**self.snapshot(),data=("test-%d"%len(self.shots)).encode(),ros_stamp=monotonic()),self.snapshot()

class Script:
    """Same next-action rule for all conditions, using only current recorded fields."""
    def __init__(self,stand,wanted,answer,missing=False):
        self.stand=stand
        self.wanted=wanted
        self.answer=answer
        self.missing=missing
        self.calls=0
        self.wall_seconds=0.
        self.request_budget=SimpleNamespace(limit=6)
        self.effort="medium"
        self.dispatch_signal=None

    def request(self,system,data,images):
        self.calls+=1
        if self.calls>6:
            raise AssertionError("fixture exhausted")
        if self.dispatch_signal:
            self.dispatch_signal.set()
        img=data["current_image_id"]
        here=heading(data["view_history"][-1]["yaw"],0.)
        def record(name,value):
            return {"object_id":name,"evidence_image_id":img,"facts":{"visible":value}}
        def move(view):
            return dict(type="move",goal=dict(x=0.,y=0.,z=0.,yaw=HEADINGS[view]*pi/2))
        old={r["object_id"]:r["facts"]["visible"] for r in data["records"]}
        if self.calls==1:
            return dict(records=[record("沙发",False)],action={"type":"record"},
                        work=[["椅子","正面","沙发",False],["窗户","左侧","椅子",self.wanted],["电视","右侧"]])
        if "椅子" not in old:
            assert here=="正面"
            if self.calls==2 and self.dispatch_signal:
                assert self.stand.exposed.wait(2.)
            if self.missing and self.calls==2:
                return dict(records=[],action={"type":"observe"})
            return dict(records=[record("椅子",self.answer)],action=move("左侧" if self.answer==self.wanted else "右侧"))
        need=(old["椅子"]==self.wanted)
        new=[]
        if here=="左侧" and need and "窗户" not in old:
            new.append(record("窗户",True))
        if here=="右侧" and "电视" not in old:
            new.append(record("电视",True))
        if need and here!="左侧" and "窗户" not in old:
            return dict(records=new,action=move("左侧"))
        if here!="右侧":
            return dict(records=new,action=move("右侧"))
        return dict(records=new,action={"type":"submit"},report=dict(outcome="accepted",include_verified=True))

def run_fixture(wanted,answer,missing,method="flexed",profile=None):
    cam=Stand()
    scripted=Script(cam,wanted,answer,missing)
    with TemporaryDirectory() as d:
        p=Path(d)
        result,_=native.run(cam,scene(wanted),p,lambda *a,**kw:None,300,model=scripted,
                  trace=Timeline(p/"timeline.jsonl"),history=profile or history(),method=method,settings=OPTS)
        events=lines(p/"flex.jsonl")
        records=result.get("records",[])
        expected={"椅子":answer,"沙发":False,"电视":True}
        if wanted==answer:
            expected["窗户"]=True
        ok=(result.get("outcome")=="accepted" and heading(cam.yaw,0.)=="右侧"
               and {r["object_id"]:r["facts"]["visible"] for r in records}==expected)
        return dict(ok=ok,expected=len(expected),reads=len(records),calls=scripted.calls,moves=cam.moves,shots=cam.shots,
                    branch=[e["branch_order"] for e in events if e.get("branch_order")],
                    arrival=[e["known"] for e in events if e["event"]=="branch-arrival"])

class InLoop(unittest.TestCase):
    def test_counterfactuals(self):
        for wanted,answer,missing in product((True,False),repeat=3):
            r=run_fixture(wanted,answer,missing)
            self.assertTrue(r["ok"],r)
            self.assertEqual(r["branch"],["G" if wanted else "P"])
            self.assertEqual(r["arrival"],[not missing])
            if missing:
                self.assertEqual(r["moves"][1],"正面")
            elif wanted and answer:
                self.assertEqual(r["moves"],["右侧","左侧","右侧"])
                self.assertEqual(r["calls"],5)
            elif not wanted and answer:
                self.assertEqual(r["moves"],["左侧","右侧"])
                self.assertEqual(r["reads"],3)
