"""Validate history on decision opportunities rather than arbitrary endpoints."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch
from statistics import mean
from time import perf_counter
import json

from research.flexed_v8.release_count import (fit,fit_competing,competing,LastReading,FAMILIES)
from scripts.flexed_v8_branch_trials import (programs,apply,observations,controls,ORDER,lines,digest,save)
from scripts.flexed_v8_bundle_control import sensor,Instrument,Camera,execute,engine,PHASES
from scripts.flexed_v8_live_slots import DUOS
from scripts.flexed_v8_custody_forecast import summary

PROTOCOL="288b79ab7c55044f066088c6c7a8985fafc2ca0209aa9d91391aeddc931a7b3a"
METHODS=("old","unconditioned","eligible","srdrone","typefly","reverse-srdrone","reverse-typefly")


def diagnostic(n,rows):
    old,cv=fit(rows)
    start=perf_counter()
    m,stats=fit_competing(rows)
    elapsed=1000*(perf_counter()-start)
    losses=stats.pop("errors")
    pilot=dict(task=n,**stats,original=old.method if old else "",use=m is not None,ms=elapsed,
        **{"all_"+k:cv.get(k) for k in FAMILIES},**{"final_"+k:losses.get(k) for k in FAMILIES})
    omitted=[]
    forward=[]
    for j,(source,v) in enumerate(rows):
        _,om=fit_competing(rows[:j]+rows[j+1:])
        omitted.append(dict(task=n,source=source,history=om["layouts"],active=om["active"],method=om["method"]))
        eligible,detail=fit_competing(rows[:j])
        previous,_=fit(rows[:j])
        if previous is None or not competing(v[:-1]):
            continue
        new=eligible.probability(v[:-1]) if eligible else None
        ref=previous.probability(v[:-1])
        forward.append(dict(task=n,target=source,used=j,active=detail["active"],method=detail["method"],
                  selected=new,last=v[-1],old=ref,old_error=(ref-v[-1])**2,
                  new_error=(new-v[-1])**2 if new is not None else None))
    return pilot,omitted,forward,m


@lru_cache(None)
def setups():
    if digest(Path("docs/FLEXED_V8_ELIGIBLE_PROTOCOL.md"))!=PROTOCOL:
        raise ValueError("Different execution scope")
    models={}
    specs=[]
    omissions=[]
    forward=[]
    identical={}
    choices,info=programs()
    for row in info:
        n=row["task"]
        variants=choices[n]
        off=variants["off"]
        target=off[0][0]
        schema=controls(target)["inspection"]
        history=observations(schema,87)
        pilot,omit,stream,m=diagnostic(n,history)
        specs.append(dict(pilot,can_apply=row["eligible"]))
        omissions.extend(omit)
        forward.extend(stream)
        if not row["eligible"]:
            identical[n]="off"
            continue
        model=LastReading(schema,ORDER,m) if m else None
        active=apply(off,model)
        if active==variants["off"]:
            identical[n]="off"
        elif active==variants["on"]:
            identical[n]="on"
        else:
            raise ValueError("A changed existing policy requires a complete replay")
        models[n]={"old":variants["on"],"unconditioned":off,"eligible":active}
    return models,(specs,omissions,forward),identical


def calendar(key,flip):
    if key not in ORDER+tuple("D"+s[1:] for s in ORDER) or flip not in (0,1):
        raise ValueError("No assigned station")
    return ("short","long")[(int(key[1:])-1+flip)%2]


def shifting(parent,flip,history):
    class Sensor(parent):
        current=None

        def request(self,prompt,data,images):
            q=data.get("question_photos")
            if not q:
                raise ValueError("Need another controller turn")
            self.current=tuple(k["view"] for k in q)
            try:
                reply=super().request(prompt,data,images)
                if self.current!=history[-1][0]:
                    raise ValueError("Clock position not matched to the actual question")
                return reply
            finally:
                self.current=None

        def slot(self):
            if self.calls==1:
                return super().slot()
            issued=getattr(self.dispatch_signal,"sites",None) or self.current
            if not issued:
                raise ValueError("Missing issued position")
            kind=calendar(issued[-1],flip)
            self.periods=PHASES[kind]
            self.duo=DUOS[kind]
            t=super().slot()
            history.append((tuple(issued),kind,self.submissions[self.calls],t-self.starts[self.calls]))
            return t
    return Sensor


def grid(models):
    for n,options in models.items():
        spec=controls(options["old"][0][0])["inspection"]
        arms=METHODS[:5]+tuple(k for k in METHODS[5:] if k in options["old"][3])
        pairs=("0101","1010") if spec.name("D1")=="extinguisher_present" else ("",)
        for j,(b,g,flip) in enumerate(product(product("01",repeat=4),pairs,(0,1))):
            for i in range(len(arms)):
                yield n,"".join(b),g,flip,arms[(j+i)%len(arms)]


def run(job,options,interp):
    n,m,fix,flip,policy=job
    method="automatic" if policy in options else policy
    params=options[policy] if policy in options else options["old"]
    history=[]
    seen={}
    last=[]
    def inspect(stack,r):
        base=r.log
        def log(kind,**info):
            if info.get("stage")=="pending" and tuple(info["incumbent"]["group"])==("S4",):
                last.append(dict(summary(info),prior=info["incumbent"]["visible"]))
            return base(kind,**info)
        stack.enter_context(patch.object(r,"log",log))
    try:
        a,b=(shifting(sensor(q,m,fix,seen),flip,history) for q in (Camera,Instrument))
        result=execute(params,m,"ordinary",method,interp,camera=a,instrument=b,
                       extra=dict(initial_pair=True),install=inspect)
        if result["complete"] and (not seen.get("reviewed") or len(history)+1!=result["calls"] or
                  len(seen["observed"])!=len(history) or result["legs"][-1]!="H" or
                  result["elapsed"]>720. or result["travel"]>240. or result["calls"]>14):
            raise ValueError("Missing final evidence")
    except (ValueError,KeyError,RuntimeError,AssertionError,TimeoutError,IndexError) as e:
        result=dict(complete=False,kind=type(e).__name__,reason=str(e)[:150])
    return dict(result,**seen,task=n,signal=m,fixture=fix,flip=flip,method=policy,
                last=last,issued=history,actual_requests=0)


def key(x):
    return tuple(x[k] for k in ("task","signal","fixture","flip","method"))


def train(path,details):
    for tag,table in zip(("TRAIN","OMIT","ROLLING"),details):
        if not (path.parent/(path.stem+"_"+tag+".csv")).exists():
            save(path.with_suffix(""),tag,table)


def main(path,resume):
    models,details,identical=setups()
    print(identical,flush=True)
    train(path,details)
    tasks=list(grid(models))
    print("registered",len(tasks),flush=True)
    old=lines(path) if resume else []
    if [key(q) for q in old]!=tasks[:len(old)]:
        raise ValueError("Unexpected prior cell")
    if len(old)<len(tasks):
        interp=engine()
        try:
            with path.open("a" if resume else "x") as out:
                for job in tasks[len(old):]:
                    r=run(job,models[job[0]],interp)
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
        finally:
            interp.close()
    rows=lines(path)
    print(digest(path),Counter((r["method"],r["complete"]) for r in rows))
    print("limits",sum(v.get("clipped",0) for v in rows),
       Counter(v.get("reason") for v in rows if not v["complete"]).most_common(5))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--resume",action="store_true")
    opt=p.parse_args()
    main(opt.out,opt.resume)
