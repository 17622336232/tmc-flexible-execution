"""Hold the ordinary assignment fixed and price the final unresolved stop."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import material_execution as work
from research.flexed_v8.conditional_choice import (Prefix,candidates,opposite)
from scripts import flexed_v8_profile_trials as compact
from scripts.flexed_v8_integrated_trials import trial,lines,digest
from scripts.flexed_v8_factors import FIRST
from scripts.flexed_v8_custody_control import pending
from scripts.flexed_v8_profile_report import CLOCK

LOCK="c68bd6b6e8c42621760e73be3086e77d268ec766e721863b7e906e73cfa07d57"
SOURCES=(("ordinary","integrated-01/grid01.jsonl",FIRST),("projected","profile-01/clocks01.jsonl",CLOCK))
CHOICE={"stay":"W-defer","move":"P-defer","photo":"P-defer",
        "arrive":"G-defer","commit":"G-defer-known"}
SELECTOR=work.select


def event(d):
    return (d["stage"]=="pending" and d["group"]==["S4"] and
            {"P-defer","G-defer","G-defer-known"}<=set(d["options"]))


def k(r):
    return r["camera"],r["task"],r["mask"],r["fixture"],r["phase"],r.get("tape",0)


def registered():
    if digest(Path("docs/FLEXED_V8_APPROACH_PROTOCOL.md"))!=LOCK:
        raise ValueError("Different window")
    for name,sub,seal in SOURCES:
        path=Path("outputs/flexed-v8")/sub
        if digest(path)!=seal:
            raise ValueError("Changed cohort")
        for row in lines(path):
            if row["arm"]=="flexed":
                yield dict(row,camera=name)


@lru_cache(None)
def selected():
    pool=list(registered())
    if Counter(v["camera"] for v in pool)!={"ordinary":490,"projected":242}:
        raise ValueError("Changed exposure")
    positions={k(x):x for x in pool if any(event(d) for d in x["decisions_live"])}
    if len(positions)!=159:
        raise ValueError("Different action opportunities")
    return positions


def jobs():
    arms=list(CHOICE)
    for j,key in enumerate(selected()):
        for i in range(len(arms)):
            yield key+(arms[(j+i)%len(arms)],)


def identity(row):
    return k(row)+(row["arm"],)


def intervention(mode,state):
    # This callback is never given a mask, a target layout or service time.
    def decide(p,f,l,frame,schema,costs,opt,age,allowed,*,stored=(),until=None,remote=None):
        start=perf_counter()
        result=SELECTOR(p,f,l,frame,schema,costs,opt,age,allowed,stored=stored,until=until,remote=remote)
        if stored or not pending(p,f,l,frame,stored,remote):
            return result
        if state:
            raise ValueError("Changed the same event twice")
        group=p.next(f,l)
        routes=[p.route(f,w,l) for w in p.active_bits(f)]
        pool=candidates(p,group,f,routes,allowed,frame.at,l,stored,opt)
        options={a.label:a for a in pool}
        standby=Prefix("W",(),l)
        options[standby.label]=standby
        if (not set(CHOICE.values())<=set(options) or len(options)!=len(pool)+1):
            raise ValueError("Missing or ambiguous legal continuation")
        act=options[CHOICE[mode]]
        checks=result["checks"]
        proof=checks.get(act.label,{})
        state.update(estimate=result["selected"],why=result["why"],observed=dict(f),
                   current=frame.at,age=age,offers=list(result["alternatives"]),
                   support=result.get("blocks",0),proof=bool(proof.get("ok")),
                   scores={a:dict(gain=z.get("gain_s"),risk=z.get("risk_delta"),cause=z.get("excluded"))
                      for a,z in result["scores"].items()})
        if not proof.get("ok") or perf_counter()>=until:
            return dict(result,selected="W",why="no-valid-certificate",pivot=None)
        if act.mode=="G":
            dest,=act.visits
            if (not f.get(opposite(dest)) or
                    any((dest,) not in path[1:] for path in routes)):
                raise ValueError("Undisclosed second stop")
        return dict(result,selected=act.label if act.visits else "W",why="registered-window",
               pivot=None,delayed=l,proof=proof,visits=act.visits,
               target=act.visits[0] if act.visits else None,return_order=act.follow,
               compute_s=perf_counter()-start)
    return decide


def intervene(job):
    role,n,m,f,t,i,mode=job
    state={}
    normal=work.MaterialWork.during
    def drive(w,ask,model,frame,known):
        if mode!="move" or not pending(w.plan,known,w.delayed,frame,(),None):
            return normal(w,ask,model,frame,known)
        with patch.dict(w.loop.options,{"movement_only":True}):
            return normal(w,ask,model,frame,known)
    with patch.object(work,"select",intervention(mode,state)),patch.object(work.MaterialWork,"during",drive):
        if role=="ordinary":
            r=trial((n,m,f,t,"flexed"),None)
        elif role=="projected":
            r=compact.execute((n,m,t,i,"flexed"),None)
        else:
            raise ValueError("Unknown camera")
    return dict(r,camera=role,tape=i,arm=mode,window=state)


def run(path,resume):
    agenda=list(jobs())
    path.parent.mkdir(exist_ok=True,parents=True)
    old=lines(path) if resume else []
    if [identity(v) for v in old]!=agenda[:len(old)]:
        raise ValueError("Changed prefix")
    print(len(agenda),"registered",len(old),"observed",flush=True)
    if len(old)<len(agenda):
        with path.open("a" if resume else "x") as out:
            for j,x in enumerate(agenda[len(old):],1+len(old)):
                v=intervene(x)
                print(json.dumps(v,allow_nan=False),file=out,flush=True)
                if not j%200:
                    print("saved",j,flush=True)
    data=lines(path)
    print(digest(path),Counter(v.get("reason") for v in data if not v["complete"]).most_common(5),
        "certificates",sum(bool(v["window"].get("proof")) for v in data),
        "missing",sum(v.get("missing",0) for v in data),"sparse",sum(v.get("thin",0) for v in data))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    run(a.path,a.resume)
