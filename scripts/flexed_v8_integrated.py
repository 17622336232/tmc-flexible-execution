"""Combine the development controller with the original boundary and fixed evidence.

Use only the archive known before the second cohort to prepare a policy.
The action calendar and the prerecorded reply player remain independent.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from copy import deepcopy
from functools import lru_cache
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
import json

from experiments.flexible_execution.adapters.original_controller import upstream
from research.flexed_v8.connection import SimulatedOpening
from research.flexed_v8.development import bind,REMOVAL
from scripts.flexed_v8_connected import (GROUPS,controls,study,filled,trained,current,digest,save)
from scripts.flexed_v8_stage_bank import root,lines,read,ARM,layout_checks
from scripts.flexed_v8_entry_pace import FULL,clocks
from scripts.flexed_v8_history_flow import installed
from scripts.flexed_v8_custody_prior import observations,first_send
from scripts.flexed_v8_joint_replay import Transcript,Player,Unsupported,agent
from scripts.flexed_v8_field_replay import denied
from scripts.flexed_v8_receipt_harness import execute
from scripts.flexed_v8_stage_control import verified_exposures

LOCK="8b93da0225b0665b0e0f05a105e45d9c1ddfaa5ed87aad587997088314a28632"


def registered():
    if digest(Path("docs/FLEXED_V8_INTEGRATED_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed integration test")


def boundaries():
    """Ceilings on overlaps, never precommitment information."""
    registered()
    for n in FULL:
        home=root(n)
        layout_checks(home,read(home/"registration.json")["config"])
        for a in ARM:
            ep=home/a
            jobs=clocks(ep)[0]
            flight=lines(ep/"private/flight/flight.jsonl")
            journal=lines(ep/"private/robot/scheduler.jsonl")
            f=jobs[0]
            start=f["dispatched_monotonic_seconds"]
            end=f["return_monotonic_seconds"]
            text=f.get("service_phase_seconds",{}).get("first_text")
            movement=next((q["t"] for q in flight if q["event"]=="move_start"),None)
            if text is not None and not 0<=text<=end-start:
                raise ValueError("Changed opening")
            last=jobs[-1]
            j0,j1=last["dispatched_monotonic_seconds"],last["return_monotonic_seconds"]
            write=last.get("connection_phase_seconds",{}).get("submitted")
            ack=next((q for q in journal if q["event"]=="receipt" and q["call"]==len(jobs)),{})
            q=last["input"].get("question_photos",())
            accepted=bool(q and ack and not ack["conflict"] and not ack["violations"]
                and ack["t"]>=j1 and ack["accepted"]==[k["view"] for k in q])
            outputs=f.get("output") or {}
            if a=="typefly":
                path=ep/"private/robot/baseline.jsonl"
                if digest(path)!=read(ep/"digests.json")["private/robot/baseline.jsonl"]:
                    raise ValueError("Changed stream clock")
                steps=[v["t"] for v in lines(path) if v["event"]=="stream-dispatch"
                       and start<=v["t"]<=end]
                emitted=end-steps[0] if steps else None
            else:
                emitted=None
            if a=="typefly" and movement is not None and movement<end and (
                     emitted is None or emitted<end-movement-1.e-6):
                raise ValueError("Flight preceded its delivered command")
            home_at=next((v["t"] for v in flight if v["event"]=="move_start" and
                            v["key"]=="H" and v["t"]>=j0),None)
            yield dict(group=n,arm=a,calls=len(jobs),opened=bool(outputs),service_s=end-start,
                 text_bound_s=end-start-text if text is not None else None,
                 action_last=bool(outputs and list(outputs)[-1]=="action"),
                 streamed_s=emitted,early_move_s=None if movement is None else max(end-movement,0.),
                 latest_measure=bool(q),count=len(q),received=accepted,
                 remaining=len(ack.get("remaining",())) if accepted else None,
                 final_window_s=(j1-j0-write if accepted and write is not None else None),
                 home_after_s=(home_at-j1 if home_at is not None else None),
                 diagnosis=(last.get("error") or {}).get("code") or ("measurement" if accepted else
                           "unresolved" if q else "controller"))


@lru_cache(None)
def parameters(cut=80):
    registered()
    if cut not in (80,87):
        raise ValueError("Only a historical prefix or a future-use sensitivity")
    boundary=min(first_send(n) for n in GROUPS)
    for n in FULL:
        if n>80:
            continue
        if max(clocks(root(n)/m)[2] for m in ARM)>=boundary:
            raise ValueError("Overlapping target")
    params=filled()
    params[0]=trained(cut)[0]
    source={}
    for n in GROUPS:
        (cfg,h,offer,scale),stops,opts,papers=installed(n,params)
        features={k:opts[k] for k in ("scalar_camera","scalar_shapes","measured_details",
                  "required_transit","stall_reserve_s")}
        setting=controls(cfg)
        records=observations(setting["inspection"],cut)
        methods={}
        for name in (*REMOVAL,"original","srdrone","typefly"):
            prepared=bind(cfg["instruction"],setting,h,method=name,
                          measurements=records,capabilities=features)
            if (prepared.settings["timing_scope"]!=setting["timing_scope"] or
                 prepared.settings["inspection"]!=setting["inspection"] or
                 prepared.settings["motion_budget"]!=setting["motion_budget"]):
                raise ValueError("New authority")
            if name=="original" and (prepared.settings is not setting or prepared.history is not h):
                raise ValueError("The native method was changed")
            methods[name]=prepared
        source[n]=cfg,methods,offer,scale,stops,papers
    return source


def replay(n,method):
    cfg,menus,*_=parameters()[n]
    ctrl=menus[method]
    if ctrl.method!="flexed":
        raise ValueError("This tape belongs to the augmented arm only")
    row=dict(group=n,program=method,complete=False,reason="",matched=0,dispatched=0,required=None,
             proposed=None,action="",elapsed_s=None,wait_s=None,adjustment_ms=None,
             P=None,G=None,adopted=None)
    received=[]
    stages=[]
    issued=[]
    try:
        tape=Transcript(n,specification=study,capabilities=controls)
        row["required"]=len(tape.records)
        transfers=denied([lines(root(n)/"flexed/private/flight/flight.jsonl")])
        class Recorded(Player):
            def __init__(self,tape,body):
                super().__init__(tape,body)
                self.ends={}

            def slot(self):
                if self.dispatch_signal is not None and self.calls<=len(tape.records):
                    record=tape.records[self.calls-1]["input"]
                    keys=tuple(q["view"] for q in record.get("question_photos",()))
                    group=tuple(getattr(self.dispatch_signal,"sites",()))
                    if not keys or keys!=group:
                        raise Unsupported("changed-question")
                    if record["geometry"]["station"]!=self.env.active:
                        raise Unsupported("changed-attachment-role")
                end=super().slot()
                self.ends[self.calls]=end
                return end

            def request(self,prompt,data,images):
                issued.append(tuple(q["view"] for q in data.get("question_photos",())))
                answer=super().request(prompt,data,images)
                if self.calls==1:
                    self.simulated_opening=SimulatedOpening(current(n))
                received.append(issued[-1])
                return answer
        def make(body):
            player=Recorded(tape,body)
            def check(goal):
                target,=[k for k,v in body.goals.items() if v==goal]
                if (body.active,target) in transfers:
                    raise ValueError("Not a measured direct movement")
                return True
            body.platform.check_goal=check
            return player
        def capture(stack,robot):
            base=robot.log
            def log(kind,**kw):
                if kind=="selection" and kw.get("stage")=="grouping":
                    row["proposed"]=kw["selected"]
                if kind=="advance":
                    stages.append(kw["selected"])
                return base(kind,**kw)
            stack.enter_context(patch.object(robot,"log",log))
        def check(body,cam,answer,log):
            delivered={r["object_id"]:r["evidence_image_id"] for r in answer["records"]}
            cam.required(delivered,answer["records"])
            exposures=verified_exposures(body,delivered,cam.asked)
            if len(exposures)!=len(answer["records"]) or len(received)!=len(tape.records):
                raise Unsupported("omitted-evidence")
            witnesses={e["exposure"] for e in log if e["event"]=="advance-photo" and
                       e.get("selected","").startswith("P")}
            return dict(adopted=len(set(exposures.values())&witnesses))
        with patch.object(agent,"SYSTEM",upstream().SYSTEM):
            result=execute(cfg,ctrl.settings,ctrl.history,make,check,configure=capture)
        row.update(complete=True,elapsed_s=result["elapsed"],wait_s=result["wait"],
                   adjustment_ms=result["cpu_ms"],P=result["P"],G=result["G"],adopted=result["adopted"])
    except Unsupported as e:
        row.update(reason=str(e))
    row.update(matched=len(received),dispatched=len(issued),action=" ".join(stages))
    return row


def write_history(prefix):
    prefix.parent.mkdir(parents=True,exist_ok=True)
    times=list(boundaries())
    if len(times)!=332:
        raise ValueError("Incomplete archive")
    save(prefix,"BOUNDARIES",times)
    rows=[]
    for n in GROUPS:
        for arm in REMOVAL:
            r=replay(n,arm)
            if arm=="flexed":
                print(n,r["matched"],r["required"],r["proposed"],r["reason"] or "same replies")
            rows.append(r)
    save(prefix,"TAPE",rows)
    print(Counter(r["reason"] for r in rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("prefix",type=Path)
    args=parser.parse_args()
    write_history(args.prefix)
