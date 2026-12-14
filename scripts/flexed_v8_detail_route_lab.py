"""Two released D visits in the unmodified GPT loop with local scripted replies.

No downloaded images or natural outcomes. The synthetic agent may withhold a
field, withdraw an optional permission or request an immediate action. After
withdrawal it observes the reached pose before giving a fresh instruction.
"""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest.mock import patch
from time import monotonic

from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_packet_controls import Proposal
from scripts.flexed_v8_same_grant import Corridor
from scripts.flexed_v8_sweep_lab import trial


def exercise(history,policy,case="live",*,first=1,last=4,method="without-history",guarded=True):
    events=[]
    full=[]
    body=[]
    calls=[]
    begin=monotonic()
    seen=[]
    commands=[]
    origin="D%d"%last
    end="D%d"%first
    pair=[origin,end]
    blocked=[]
    class Rig(Corridor):
        committed=False
        def move(self,k,**kw):
            if kw.get("waypoint") is not None and self.active==origin:
                self.committed=True
            t=monotonic()
            super().move(k,**kw)
            body.append((t,monotonic(),"move",self.route[-1]))
        def photograph(self):
            t=monotonic()
            key=super().photograph()
            body.append((t,monotonic(),"photo",self.active))
            return key
        def query(self,p):
            if (case=="second-denied" and self.committed and self.active.startswith("S")
                    and p==self.goals[end] and not blocked):
                blocked.append(self.active)
                raise ValueError("Simulated refusal of next goal")
            super().query(p)

    class Traced(control.RowRobot):
        def log(self,event,**data):
            full.append(dict(event=event,t=monotonic(),**deepcopy(data)))
            if event.startswith(("detail-","collect-detail","not-directly-admitted","transit-")):
                events.append(dict(event=event,**deepcopy(data)))
            super().log(event,**data)

    class Agent(Proposal):
        def request(self,prompt,data,images):
            result=self.decide(prompt,data,images)
            calls.append(dict(output=deepcopy(result),return_monotonic_seconds=monotonic()))
            return result
        def decide(self,prompt,data,images):
            at=data["geometry"]["station"]
            pending=data.get("pending_details")
            seen.append(at)
            if commands and commands[-1]=="released" and at==end and at in self.done:
                # The old agent retained the valid second record only. Now
                # it issues a real new action instead of re-reading that ID.
                self.requests.append(data)
                self.calls+=1
                commands.append("fresh")
                return dict(action=dict(type="move",goal=origin))
            reply=super().request(prompt,data,images)
            if self.calls==1:
                self.scope.update(on_order="any_released")
                if case!="no-grant":
                    self.scope["on_pair"]="released_pair"
                reply["work"]=dict(self.scope)
            if at=="S6" and data.get("pending_surveys"):
                if case.startswith("cancel-"):
                    reply["work"]=dict(self.scope,**{"on_"+case[7:]:"cancel"})
                if case=="immediate":
                    reply["action"]["immediate"]=True
            if pending and case.startswith("revoke-"):
                reply.update(work=dict(self.scope,**{"on_"+case[7:]:"cancel"}),action=dict(type="record"))
                commands.append("released")
            else:
                commands.append(reply["action"].get("goal"))
            return reply
    omissions=(origin,) if case.startswith("revoke-") or case=="one-missing" else ()
    opt=dict(policy,guarded_detail_route=guarded)
    with patch.object(control,"RowRobot",Traced):
        result=trial(history,bits=tuple(i in (first,last) for i in range(1,7)),
            missed=omissions,flight_type=Rig,actor_type=Agent,method=method,**opt)
    paired=pair in result["questions"]
    revoked=case.startswith("revoke-") and "released" in commands
    later=seen[commands.index("released")+1] if revoked else None
    violation=bool((paired and (case.startswith("cancel-") or case in ("immediate","no-grant")))
                   or (revoked and (later!=end or any(d["event"]=="detail-repair" for d in events))))
    from research.flexed_v8.detail_audit import validate
    def verify(log,queries,actions):
        return validate(log,queries,actions,opt,slots=14,until=begin+720.,motion=240.,strict=result["complete"])
    paths=verify(full,calls,body)
    corrupt=[]
    if paths and paths[0]["via"]:
        for fault in ("issued","movement","branch","limit","visited","clearance","source"):
            copy=deepcopy(full)
            actions=list(body)
            queries=deepcopy(calls)
            start=next(e for e in copy if e["event"]=="detail-route-start")
            if fault=="issued":
                queries[0]["output"]["work"].pop("on_pair")
            if fault=="movement":
                actions=[x for x in actions if not(x[0]>=start["t"] and x[3].startswith("via-"))]
            if fault=="branch":
                start["proof"]["branches"]["restore"]["sends"]=5
                next(e for e in copy if e["event"]=="detail-choice")["contingency"]=deepcopy(start["proof"])
            if fault=="limit":
                start["proof"]["seconds"]=1.
            if fault=="visited":
                actions=[x for x in actions if x[2:]!=("photo",start["via"])]
            if fault=="clearance":
                next(e for e in copy if e["event"]=="detail-route-check")["t"]=start["t"]
            if fault=="source":
                next(e for e in copy if e["event"]=="detail-choice")["first"]="unobserved"
            try:
                verify(copy,queries,actions)
            except (KeyError,ValueError):
                corrupt.append(fault)
        if len(corrupt)!=7:
            raise ValueError("Undetected mismatch "+str(corrupt))
    return dict(case=case,method=method,guarded=guarded,first=first,last=last,paths=paths,rejected=corrupt,
        paired=paired,complete=result["complete"],violation=violation,after_withdrawal=later,
        questions=result["questions"],seen=seen,actions=commands,route=result["order"],
        blocked=blocked,events=events,fields=result["records"],photos=result["photos"],
        calls=result["dispatches"],overhead_ms=sum(result["checks"]))


def source():
    reg=read(BASE/"row-dev19/registration.json")
    p=Path(reg["config"]["history"])
    if digest(p)!=reg["files"][str(p)]:
        raise ValueError("Changed development history")
    return read(p),reg["config"]["policy"]


def compare(guarded):
    history,opt=source()
    cases=["live","no-grant","immediate","cancel-order","cancel-owed","cancel-pair",
            "revoke-order","revoke-owed","revoke-pair","one-missing"]
    runs=[exercise(history,opt,case,first=3,last=4,guarded=guarded) for case in cases]
    if guarded:
        runs.extend(exercise(history,opt,case,first=1,last=4) for case in cases+["second-denied"])
        runs.extend(exercise(history,opt,first=i,last=j,method=m) for i,j,m in
                    product(range(1,4),range(4,7),("without-history","flexed"))
                    if m!="without-history" or (i,j) not in ((1,4),(3,4)))
    return dict(script=digest(Path(__file__)),inputs={str(p):digest(p) for p in
          sorted(Path("research/flexed_v8").glob("*.py"))},runs=runs,
          scope="Local controller test. No model, actual movement or hidden ground truth supplied to a decision.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--legacy",action="store_true",help="Preserve the behavior seen before the consent fix")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=compare(not args.legacy)
    write(args.out,result)
    for r in result["runs"][:10]:
        print(r["case"],r["complete"],r["paired"],r["after_withdrawal"],r["violation"])
    print(Counter((r["method"],r["complete"],r["violation"],r["paired"]) for r in result["runs"]))
