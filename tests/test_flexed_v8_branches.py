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


def setUpModule():
    # The fake model never interprets the system text. A GitHub source
    # archive lacks the private upstream Git blob. Keep the actual loop,
    # ledger and motion code in these tests, replacing *only* that string
    # when the file is absent. A mismatched digest is still an error.
    from unittest.mock import patch
    try:
        native.upstream()
    except FileNotFoundError:
        placeholder=patch.object(native,"upstream",return_value=SimpleNamespace(SYSTEM="Offline scripted test."))
        placeholder.start()
        unittest.addModuleCleanup(placeholder.stop)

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
class ReceiptDeferral(unittest.TestCase):
    def settings(self):
        return dict(OPTS,mixed_at_receipt=True)

    def calibration(self):
        h=history()
        h["joint_history"]=[dict(block=key,n=2,views=sorted(["正面","右侧"]),seconds=3.0,complete=True)
                            for key in ("a","b")]
        h["motions"]["正面右侧"]=[.4]
        return h

    def test_requires_usable_present_source_and_support(self):
        from research.flexed_v8.room_policy import deferred_at_receipt
        contract=inspect_contract(scene(True))
        def trial(history,remaining=295,expires=1e6,kind="record",early=True,method="flexed"):
            q=Ledger(contract,"s")
            photo=Photo("first","正面","x",1.,"s",expires=expires)
            binding=q.bind([photo],2.,"s")
            reply=dict(action=dict(type=kind),records=[dict(object_id="沙发",evidence_image_id="first",
                          facts=dict(visible=False))],work=[[w.name,w.view,*w.gate] for w in contract.work] if early else [])
            accepted=q.accept(binding,reply,3.,"s")
            return deferred_at_receipt(q,"正面",reply,accepted,history,{},dict(STATE,remaining=remaining),
                                       self.settings(),method,3.)
        h=self.calibration()
        self.assertEqual(trial(h)["branch_order"],"D")
        self.assertIsNone(trial(h,kind="move"))
        self.assertIsNone(trial(h,expires=10))
        self.assertIsNone(trial(h,method="common"))
        self.assertIsNone(trial(h,early=False))
        self.assertNotEqual(trial(h,remaining=100)["branch_order"],"D")
        self.assertFalse(trial(h,remaining=290)["proof"]["D"]["admitted"])
        self.assertEqual(trial(h)["proof"]["D"]["bound"],293.25)
        h["joint_history"][0]["complete"]=False
        self.assertEqual(trial(h)["scores"]["D"]["excluded"],"insufficient-quality")
        h["joint_history"][0].update(complete=True,n=3)
        self.assertNotEqual(trial(h)["branch_order"],"D")

    def test_both_new_answers_bound_and_repair(self):
        class PairModel(Script):
            def request(self,system,data,images):
                if self.calls==0:
                    return super().request(system,data,images)
                self.calls+=1
                if self.calls>4:
                    raise AssertionError("unbounded repair")
                here=heading(data["view_history"][-1]["yaw"],0.)
                img=data["current_image_id"]
                def row(name,value,source=img):
                    return dict(object_id=name,evidence_image_id=source,facts={"visible":value})
                def submit(rows):
                    return dict(records=rows,action=dict(type="submit"),report=dict(outcome="accepted",include_verified=True))
                if self.calls==2:
                    assert here=="右侧" and len(images)==2
                    records=[row("电视",True)]
                    if self.missing:
                        return dict(action=dict(type="record"),records=records)
                    return submit(records+[row("椅子",False,"onboard_0001")])
                if self.calls==3:
                    assert here=="正面"
                    return dict(records=[row("椅子",False)],action=dict(type="move",
                                goal=dict(x=0.,y=0.,z=0.,yaw=-pi/2)))
                assert here=="右侧"
                return submit([])
        for missing in (True,False):
            with TemporaryDirectory() as d:
                p=Path(d)
                cam=Stand()
                model=PairModel(cam,True,False,missing)
                result,_=native.run(cam,scene(True),p,lambda *a,**kw:None,300,model=model,
                       trace=Timeline(p/"timeline.jsonl"),history=self.calibration(),
                       method="flexed",settings=self.settings())
                self.assertEqual(result["outcome"],"accepted")
                self.assertEqual({q["object_id"] for q in result["records"]},{"沙发","椅子","电视"})
                self.assertEqual(cam.moves,["右侧","正面","右侧"] if missing else ["右侧"])
                self.assertEqual(model.calls,4 if missing else 2)
                events=lines(p/"flex.jsonl")
                self.assertEqual([e["complete"] for e in events if e["event"]=="mixed-return"],[not missing])
                self.assertFalse([e for e in events if e["event"]=="during-service"])

    def test_d_does_not_claim_overlap_or_prior_read(self):
        from research.flexed_v8.schedule import metrics
        b=discover_branch(prefix(True),"正面")
        motion={a+d:abs(HEADINGS[a]-HEADINGS[d]) for a,d in product(HEADINGS,repeat=2)}
        q=Durations(motion,.25,5.,.05,{})
        for outcome in ("N","Y","?Y","?N"):
            c,_,events=simulate(b,"D",outcome,3.,q)
            self.assertEqual([k for a,t,k,n in c.spans[:3]],["move","photo","model"])
            self.assertEqual(metrics(c.spans)["overlap_s"],0)
            self.assertLessEqual(metrics(c.spans)["calls"],4)
            for start,_,kind,name in c.spans:
                if kind=="model" and name==b.optional:
                    self.assertTrue(outcome.endswith("Y"))
                    self.assertGreaterEqual(start,events[-1][0])
FINAL_CFG=read("config/flexed_v8_terminal.json")

def pair_history():
    h=history()
    h["medium"].extend(dict(key="next%d"%i,block=str(i),n=3,duration=4.5,
                        phase="continuation",ok=True) for i in range(4))
    h["receipt_workloads"]=[dict(first=["正面","椅子"],second=target,
            seconds=4.8 if not target else 5.1,block=str(i),complete=True)
            for target in (None,["左侧","窗户"],["右侧","电视"]) for i in range(4)]
    h["motions"]={"正面左侧":[.8],"正面右侧":[4.6]}
    return h


def terminal_trial(case,h,kind="record",*,licensed=True,complete=True,
                   expiry=500.,fresh=False,mode="flexed",sends=5,seconds=290.,value=False,
                   shown=True):
    from research.flexed_v8.room_policy import deferred_at_receipt
    c=inspect_contract(case["instruction"])
    if not licensed:
        c=replace(c,work=c.work[:-1]+(replace(c.work[-1],allow_early=False),))
    if fresh:
        c=replace(c,work=(c.work[0],replace(c.work[1],fresh_after=2.5),c.work[2]))
    ledger=Ledger(c,"v")
    bound=ledger.bind([Photo("first","正面","sig",1.,"v",expires=expiry)],2.,"v")
    reply={"action":{"type":kind},
           "records":[dict(object_id=c.work[0].name,evidence_image_id="first",
                           facts=dict(visible=value))] if shown else [],
           "work":[[w.name,w.view,*w.gate] for w in c.work[:3 if complete else 2]]}
    accepted=ledger.accept(bound,reply,3.,"v")
    return deferred_at_receipt(ledger,"正面",reply,accepted,h,{},
            dict(images=1,elapsed=0.,remaining=seconds,sends=sends),
            FINAL_CFG["policy"],mode,3.)


class TerminalContrast(unittest.TestCase):
    def test_uses_held_source_and_keeps_strong_alternative(self):
        left,right=FINAL_CFG["cases"]
        h=pair_history()
        l=terminal_trial(left,h)
        r=terminal_trial(right,h)
        self.assertEqual(l["branch_order"],"D")
        self.assertTrue(l["against_reference"]["accepted"])
        self.assertEqual(r["branch_order"],"W")
        self.assertTrue(r["scores"]["D"]["accepted"])
        self.assertFalse(r["against_reference"]["accepted"])
        self.assertEqual(terminal_trial(right,h,mode="without-early")["branch_order"],"D")
        self.assertEqual(terminal_trial(left,h,mode="without-history")["branch_order"],"W")
        for params in [dict(sends=2),dict(seconds=212.)]:
            self.assertFalse(terminal_trial(left,h,**params)["proof"]["D"]["admitted"])

    def test_unavailable_and_permission_controls(self):
        left=FINAL_CFG["cases"][0]
        h=pair_history()
        for params in [dict(licensed=False),dict(kind="move"),dict(complete=False),
                       dict(shown=False),dict(expiry=3.5),dict(fresh=True),dict(value=True),
                       dict(mode="common"),dict(mode="without-defer")]:
            with self.subTest(params=params):
                self.assertIsNone(terminal_trial(left,h,**params))
        h["receipt_workloads"][4]["complete"]=False
        self.assertEqual(terminal_trial(left,h)["why"],"insufficient-receipt-support")
        h=pair_history()
        h["receipt_workloads"]=[]
        self.assertEqual(terminal_trial(left,h)["why"],"insufficient-receipt-support")

    def test_declined_or_incomplete_answer_stays_in_cohort(self):
        from scripts.flexed_v8_refresh import record_observed
        from hashlib import sha256
        anchor=dict(position=dict(x=0.,y=0.,z=0.),yaw=0.)
        with TemporaryDirectory() as d:
            folder=Path(d)
            for n,angle in (("a",0.),("b",pi/2)):
                (folder/(n+".jpg")).write_bytes(n.encode())
                (folder/(n+".json")).write_text(json.dumps(dict(anchor,yaw=angle,ros_stamp=1.,
                                             sha256=sha256(n.encode()).hexdigest())))
            def call(ids,t,answer):
                return dict(input=dict(current_image_id=ids[-1],recent_images=[dict(image_id=i) for i in ids[:-1]]),
                         dispatched_monotonic_seconds=t,return_monotonic_seconds=t+1,
                         image_sha256=[sha256(i.encode()).hexdigest() for i in ids],output=answer)
            first=call("a",2,dict(records=[dict(object_id="沙发",evidence_image_id="a",facts=dict(visible=False))]))
            for ans in (None,dict(records=[]),dict(records=[dict(object_id="椅子",evidence_image_id="a",facts=dict(visible=True))])):
                model=dict(receipt_workloads=[])
                record_observed(model,FINAL_CFG["cases"][0]["instruction"],[first,call("ab",4,ans)],anchor,
                                "trace","common",folder,False)
                self.assertEqual(len(model["receipt_workloads"]),1)
                self.assertFalse(model["receipt_workloads"][0]["complete"])

    def test_terminal_controller_and_recovery(self):
        class Paired(Script):
            def request(self,system,data,images):
                self.calls+=1
                if self.calls>4:
                    raise AssertionError("too many repair calls")
                img=data["current_image_id"]
                pose=heading(data["view_history"][-1]["yaw"],0.)
                def rec(name,source=img):
                    return dict(object_id=name,evidence_image_id=source,facts=dict(visible=name=="窗户"))
                def finish(items):
                    return dict(action=dict(type="submit"),records=items,report=dict(outcome="accepted",include_verified=True))
                if self.calls==1:
                    return dict(action=dict(type="record"),records=[rec("沙发")],
                                work=[["椅子","正面","沙发",False],["窗户","左侧"]])
                if self.calls==2:
                    assert pose=="左侧" and len(images)==2
                    rows=[rec("椅子","onboard_0001"),rec("窗户")]
                    return finish([r for r in rows if r["object_id"] not in self.missing])
                if pose=="正面":
                    return dict(action=dict(type="move",goal=dict(x=0.,y=0.,z=0.,yaw=pi/2)),records=[rec("椅子")])
                return finish([rec("窗户")] if "窗户" in self.missing else [])
        for gap,n in (((),2),(("椅子",),4),(("窗户",),3),(("窗户","椅子"),4)):
            with self.subTest(gap=gap),TemporaryDirectory() as d:
                cam=Stand()
                model=Paired(cam,True,False,gap)
                p=Path(d)
                result,_=native.run(cam,FINAL_CFG["cases"][0]["instruction"],p,lambda *a,**kw:None,300,
                    model=model,trace=Timeline(p/"timeline.jsonl"),history=pair_history(),
                    method="flexed",settings=FINAL_CFG["policy"])
                trace=lines(p/"flex.jsonl")
                self.assertEqual(model.calls,n)
                self.assertEqual([x["complete"] for x in trace if x["event"]=="mixed-return"],[not gap])
                self.assertEqual(result["outcome"],"accepted")
                self.assertEqual({r["object_id"] for r in result["records"]},{"沙发","椅子","窗户"})
                self.assertEqual(heading(cam.yaw,0.),"左侧")
                self.assertFalse([e for e in trace if e["event"]=="during-service"])
PLAIN=read("config/flexed_v8_plain.json")

class NativeMemory(unittest.TestCase):
    def test_closed_scope_mentions_never_supply_an_answer(self):
        from research.flexed_v8.evidence import pending_mentions
        c=inspect_contract(PLAIN["cases"][0]["instruction"])
        facts={"沙发":False}
        def get(text,*,action="record",accepted=("沙发",),view="正面"):
            reply=dict(memory=text,action=dict(type=action))
            return pending_mentions(c,facts,reply,accepted,view)
        words="还需检查椅子和左侧窗户"
        self.assertEqual(set(get(words)),set(c.work[1:]))
        for text in ["还需检查椅子","椅子和右侧窗户待检查","椅子和左侧窗户不用再检查",
                     "核实左侧窗户","暂不允许检查椅子和左侧窗户，待确认",None]:
            self.assertEqual(get(text),())
        self.assertFalse(get(words,accepted=()))
        self.assertFalse(get(words,view="左侧"))
        self.assertFalse(get(words,action="move"))
        facts["沙发"]=True
        self.assertFalse(get(words))
        self.assertEqual(facts,{"沙发":True})

    def test_full_original_system_with_each_direction(self):
        class Model(Script):
            def request(self,system,data,images):
                self.calls+=1
                assert system==self.text
                if self.dispatch_signal:
                    self.dispatch_signal.set()
                current=data["current_image_id"]
                def rec(name,source):
                    return dict(object_id=name,evidence_image_id=source,facts=dict(visible=name==self.goal.name))
                if self.calls==1:
                    return dict(records=[rec("沙发",current)],action=dict(type="record"),
                                memory=f"待检查椅子、{self.goal.view}{self.goal.name}")
                if self.calls==2 and self.goal.view=="右侧":
                    assert self.stand.exposed.wait(2.)
                    return dict(records=[rec("椅子",current)],
                                action=dict(type="move",goal=dict(x=0.,y=0.,z=0.,yaw=-pi/2)))
                assert heading(data["view_history"][-1]["yaw"],0.)==self.goal.view
                pending=[rec(self.goal.name,current)]
                if self.calls==2:
                    pending.append(rec("椅子","onboard_0001"))
                return dict(records=pending,action=dict(type="submit"),
                            report=dict(outcome="accepted",records=data["records"]+pending))
        for i,c in enumerate(PLAIN["cases"]):
            with self.subTest(task=c["id"]),TemporaryDirectory() as d:
                cam=Stand()
                model=Model(cam,True,False)
                model.text=native.upstream().SYSTEM
                contract=inspect_contract(c["instruction"])
                self.assertEqual(contract,inspect_contract(FINAL_CFG["cases"][i]["instruction"]))
                model.goal=contract.work[-1]
                p=Path(d)
                result,_=native.run(cam,c["instruction"],p,lambda *a,**kw:None,300,model=model,
                    trace=Timeline(p/"timeline.jsonl"),history=pair_history(),
                    method="flexed",settings=PLAIN["policy"])
                trace=lines(p/"flex.jsonl")
                self.assertEqual(result["outcome"],"accepted")
                self.assertEqual(len(result["records"]),3)
                self.assertEqual(sum(t["event"]=="memory-proposal" for t in trace),1)
                self.assertEqual(sum(t["event"]=="mixed-move" for t in trace),1-i)
                self.assertEqual(sum(t["event"]=="during-service" for t in trace),i)
                self.assertEqual(model.calls,2+i)
class PhaseAwareEligibility(unittest.TestCase):
    def test_structural_entry_error_only_after_fresh_evidence(self):
        h=history()
        for rec in h["medium"]:
            rec.update(phase="continuation",status="complete")
        h.update(phase_clock=True)
        h["medium"].extend(dict(key="open-%d"%i,n=1,phase="entry",ok=i!=0,
                status="complete" if i else "invalid_metadata",duration=5.,block=str(i)) for i in range(8))
        raw=prefix(False)
        self.assertEqual(select(raw,"正面",h,{},dict(STATE,accepted_entry=True),OPTS)["selected"],"wait")
        self.assertEqual(select(raw,"正面",h,{},STATE,OPTS,"without-history")["selected"],"wait")
        first=raw.contract.work[0]
        real=Ledger(raw.contract,"s")
        attachment=real.bind([Photo("p","正面","x",1.,"s")],2.,"s")
        answer=dict(action=dict(type="record"),work=[[w.name,w.view,*w.gate] for w in real.contract.work],
                    records=[dict(object_id=first.name,facts=dict(visible=False),evidence_image_id="p")])
        self.assertEqual(real.accept(attachment,answer,3.,"s"),[first.name])
        policy=select(real,"正面",h,{},STATE,OPTS)
        self.assertEqual(policy["branch_order"],"P")
        self.assertTrue(policy["entry_stress"]["physical_only"])
        self.assertEqual(policy["entry_stress"]["fraction"],.125)
        self.assertEqual(policy["proof"]["G"]["reason"],"unverified-additional-service")
        self.assertFalse(h["medium"][8]["ok"])
        for status in ("unresolved","metadata_blocked","metadata_refused","rate_limit_exceeded"):
            with self.subTest(status=status):
                h["medium"][8]["status"]=status
                self.assertEqual(select(real,"正面",h,{},STATE,OPTS)["selected"],"wait")
        h["medium"][8].update(phase="continuation",n=2,status="invalid_metadata")
        self.assertEqual(select(real,"正面",h,{},STATE,OPTS)["selected"],"wait")

    def test_metadata_classification_does_not_hide_a_refusal(self):
        from scripts.flexed_v8_refresh import dropped_metadata
        err=dict(type="TransportError",code="unsupported_output",status=200)
        result=dict(error=dict(err,trace=[["responses_transport.py",266,"_metadata_event"],
                                           ["responses_transport.py",251,"reject"]]))
        self.assertFalse(dropped_metadata(dict(error=err),result,dict(files={})))
        for value in ("metadata_invalid","metadata_refused","metadata_blocked","unknown"):
            self.assertFalse(dropped_metadata(dict(error=dict(err,diagnostic=value)),result,dict(files={})))
        self.assertTrue(dropped_metadata(dict(error=dict(err,diagnostic="metadata_stage_unknown")),result,dict(files={})))
        self.assertFalse(dropped_metadata(dict(error=dict(err,diagnostic="metadata_stage_unknown")),
                                         dict(result,external="rate_limit_exceeded"),dict(files={})))
