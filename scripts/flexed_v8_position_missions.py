"""Matched full-task counterfactuals on signed ordinary first decisions.

The actuator receives no reference grades, next returned readings, scene seed
or future phase. The wrapper records proposals at dispatch and reconciles
them with physically charged spans and the independent verifier afterward.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json

from research.flexed_v8.position_choice import Panel
from research.flexed_v8.referee import lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_bundle_results import (read as existing,check,design,PHASES,CAMPUS,FIXTURES,
                                            plans)
from scripts.flexed_v8_bundle_control import sensor,Camera,Instrument
from scripts.flexed_v8_mixed_compare import execute
from scripts.flexed_v8_material_ablation import BodyClock
from scripts.flexed_v8_position_sources import BASE,calibrations
from scripts.flexed_v8_position_history import restore

FROZEN=BASE/"bundle-01/trial01.jsonl"
MODES=("wait","prefetch","closest","mean","adaptive")
COLUMNS=("task","mask","fixture","phase","strategy")


def prepare(parameters,clock,method,forecast=None):
    (cfg,h,offer,old),stops,opt,programs=parameters
    where=cfg["transfer"]["scene"]
    poses=BodyClock(Path("."),where).goals
    motion=Panel.bind(poses,[a for a in (forecast or clock) if a["scene"]==where])
    if not motion.available(poses,4):
        raise ValueError("Missing position history")
    return ((cfg,dict(h,position_panel=motion.coverage(),ordered_primary=restore()),offer,clock),stops,
            dict(opt,position_method=method),programs)


def run_case(parameters,job,*,observe=None):
    n,mask,other,tier,method=job
    scenes={}
    audit={}
    branch=[]
    def install(stack,r):
        normal=r.log
        scenes["body"]=r.flight
        def record(kind,**data):
            if kind=="selection" and "position" in data:
                branch.append(dict(step=data["step"],kind="quote",at=r.flight.now,
                              status=data["why"],elapsed=data["compute_s"],
                              balance=data.get("proof",{}).get("motion"),
                              outstanding=sorted(v.name for v in r.ledger.outstanding),
                              visible=dict(r.ledger.facts),**{"position":data["position"]}))
            if kind=="advance" and data.get("selected")=="position":
                branch.append(dict(kind="launch",step=data["step"],at=data["_issued_at"],
                        sent=data["sent"],written=data["local_write"],site=data["site"],
                        origin=data["origin"],prior=sorted(r.flight.visited)))
            if kind=="intermediate-arrival" and data.get("remaining")=="pending-release":
                branch.append(dict(kind="arrive",step=data["step"],at=r.flight.now,
                                   site=r.active(),pictures=len(r.flight.frames)))
            if kind=="pair-follow":
                branch.append(dict(kind="next",step=data["step"],at=r.flight.now,site=data["next"],
                                   after=sorted(r.ledger.facts),permitted=r.ledger.permits(data["next"])))
            normal(kind,**data)
        stack.enter_context(patch.object(r,"log",record))
        if observe:
            observe(stack,r)
    def issued(parent):
        class Recorded(sensor(parent,mask,other,audit)):
            def required(self,results,records):
                # This callback is only reached after final delivery.
                reply=super().required(results,records)
                scenes["camera"]=self
                return reply
        return Recorded
    result=execute(parameters,mask,tier,"automatic",extra=dict(initial_pair=True),
                   camera=issued(Camera),instrument=issued(Instrument),install=install)
    if not result["complete"] or not audit.get("reviewed") or result["asked"]!=audit["observed"]:
        raise ValueError("Source or obligation mismatch")
    env=scenes["body"]
    c=scenes["camera"]
    starts=[e for e in branch if e["kind"]=="launch"]
    ends=[e for e in branch if e["kind"]=="arrive"]
    quotes=[e for e in branch if e["kind"]=="quote"]
    if len(starts)!=len(ends) or len(starts)>1:
        raise ValueError("Unsupported position program length")
    hidden=0.
    destination=chosen=""
    for l,e in zip(starts,ends):
        step=l["step"]
        k=chosen=e["site"]
        q,=[q for q in quotes if q["step"]==step and q["position"].get("selected")==k
            and q["status"]=="measured-survey-stop"]
        after,=[x for x in branch if x["step"]==step and x["kind"]=="next"]
        destination=after["site"]
        paid=[name for a,b,op,name in env.spans if op=="move" and
                  l["at"]<=a<=b<=e["at"]]
        if (not l["sent"]<=l["written"]<=q["at"]<=l["at"]<c.ends[step]<=after["at"]
                or e["at"]>after["at"] or k!=l["site"] or not k.startswith("S") or
                k not in l["prior"] or k==l["origin"] or paid!=[k] or
                not after["permitted"] or any(op=="photo" and
                      l["at"]<=a<after["at"] for a,b,op,name in env.spans)):
            raise ValueError("An early stop gained a reading or bypassed its grant")
        hidden=min(c.ends[step],e["at"])-l["at"]
    keys=("complete","elapsed","wait","travel","shots","calls","release","used","widths","cpu_ms",
          "clipped","cancelled","process_ms","peak_ms","legs","fields","model_only","P","G","thin","missing")
    out={k:result[k] for k in keys}
    return dict(dict(zip(COLUMNS,job)),**out,position=chosen,then=destination,hidden=hidden,events=branch,
              prices=len(quotes),actual_requests=0,observed=audit["observed"],
              checks_ms=1000*sum(q["elapsed"] for q in quotes),reported=audit.get("reported"))


def order(methods=MODES):
    for n,mask_set in design().items():
        for j,(m,f,t) in enumerate(product(sorted(set(mask_set)),FIXTURES if n in CAMPUS else ("",),PHASES)):
            for i in range(len(methods)):
                yield n,m,f,t,methods[(i+j)%len(methods)]


def old_programs(participants):
    original=existing(FROZEN,participants)
    check(original)
    return {k:x for k,x in original.items()
            if k[-1] in ("automatic","srdrone","typefly","reverse-srdrone","reverse-typefly")}


def run(path,resume=False):
    old=plans()
    baseline=old_programs(old)
    _,_,timings=calibrations()
    arms={(n,a):prepare(p,timings,a) for n,p in old.items() for a in MODES}
    jobs=list(order())
    if len(jobs)!=490*len(MODES):
        raise ValueError("Design changed")
    completed=lines(path) if resume else []
    if [tuple(v[k] for k in COLUMNS) for v in completed]!=jobs[:len(completed)]:
        raise ValueError("Invalid resume position")
    if len(completed)<len(jobs):
        with path.open("a" if resume else "x") as out:
            for i,job in enumerate(jobs[len(completed):],len(completed)):
                n,m,f,t,a=job
                try:
                    row=run_case(arms[n,a],job)
                    prior=baseline[n,m,f,t,"automatic"]
                    row.update(same_questions=row["observed"]==prior["observed"],
                               same_fields=(row["fields"],row["reported"])==(prior["fields"],prior.get("reported")))
                except (ValueError,KeyError,RuntimeError,TimeoutError,AssertionError) as exc:
                    row=dict(dict(zip(COLUMNS,job)),complete=False,error=type(exc).__name__,
                             message=str(exc)[:150],actual_requests=0)
                print(json.dumps(row,allow_nan=False),file=out,flush=True)
                if (i+1)%350==0:
                    print(i+1,"of",len(jobs),flush=True)
    rows=lines(path)
    print(len(rows),digest(path),Counter((v["strategy"],v["complete"]) for v in rows))
    print("Departures",Counter((v["task"],v["strategy"],v.get("position")) for v in rows if v.get("position")))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.path,args.resume)
