"""Intervene on the valuation of a continuation. No estimator sees evaluation answers."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

from research.flexed_v8.staged import Staged
from research.flexed_v8.stage_pricing import pack,decide
from research.flexed_v8.capacity_cost import choices
from scripts.flexed_v8_stage_missions import proposal,STUDIES,SIX
from scripts.flexed_v8_six_results import save,digest

LOCK="1ccc3e7ed9e306354622d5501ca54609c31338f38784f5bc9f3c8217b3a12c4b"
CONDITIONS=("old","continuation","shift","enumerate")


def settings(scene,early,collective,width,cut):
    _,config,_=proposal(scene,early,collective,width,cut,"experience",mix=True)
    return config["staged"]


def approve(panel,arm):
    if arm not in CONDITIONS:
        raise ValueError("Not a registered intervention")
    return replace(panel,mode="generic" if arm=="enumerate" else "experience",
                   recourse=arm!="old",ambiguity=arm in ("shift","enumerate"))


def at(panel,observed,here,held):
    start=perf_counter()
    until=start+.04
    job=panel.job()
    p=Staged(job.order,tuple("D"+s[1:] for s in reversed(job.order)),False,False,True,True,True,
             False,(),"evt",collective=job.collective,gated=True,follow_implicit=True,
             width_implicit=True,cut=job.cut,width=job.capacity)
    state=dict(zip(p.head,observed))
    candidates=tuple(choices(job,state,here,()))
    edit,scores=pack(panel,candidates,state,here,held,until,plan=p)
    elapsed=perf_counter()-start
    if scores.get("veto") or elapsed>.04:
        return dict(selected="W",decision="unknown",active=False,amount=None,prior=None,
                    prefix_ms=elapsed*1000,pending_ms=None,why=scores.get("veto","limit"))
    if edit.kind!="W":
        return dict(selected=edit.label,decision="different",active=True,amount=None,prior=None,
                    prefix_ms=elapsed*1000,pending_ms=None,why="new-request")
    if job.collective:
        return dict(selected="W",decision="W",active=True,amount=None,prior=None,
                    prefix_ms=elapsed*1000,pending_ms=0.,why="row-barrier")
    start=perf_counter()
    origin=p.tail[-1]
    available={"W":""}
    for x in choices(job,state,here,panel.history[0].stops):
        if x.target:
            available[x.kind]=x.target
    mode,meta=decide(panel,p,state,p.tail,available,0.,origin,start+.04)
    usage=perf_counter()-start
    active=bool(meta.get("eligible")) and usage<.04
    gain=meta.get("decision_gain",{})
    possible=[v for k,v in scores.items() if k not in ("W","continuation")]
    return dict(selected=edit.label,decision=mode,active=active,
        amount=max([v for k,v in gain.items() if k!="W"],default=None),prior=max(possible,default=None),
        prefix_ms=elapsed*1000,pending_ms=usage*1000,why="available" if active else "pending-limit")


def survey():
    if digest(Path("docs/FLEXED_V8_CONTINUATION_PROTOCOL.md"))!=LOCK:
        raise ValueError("Unregistered continuation")
    for scene,early,collective in STUDIES:
        for w in (3,4):
            panel=settings(scene,early,collective,w,w)
            prefixes=[(False,)*w] if collective else product((False,True),repeat=w)
            for pre in prefixes:
                for arm in CONDITIONS:
                    row=at(approve(panel,arm),pre,SIX[w],True)
                    yield dict(scene=scene,early=early,barrier=collective,width=w,
                               received="".join(str(int(k)) for k in pre),treatment=arm,**row)


def audit(grid):
    groups={}
    for x in grid:
        k=tuple(x[q] for q in ("scene","early","barrier","width","received"))
        groups.setdefault(k,{})[x["treatment"]]=x
    for k,v in groups.items():
        if set(v)!=set(CONDITIONS):
            raise ValueError("Incomplete comparison")
        if not all(z["active"] for z in v.values()):
            continue
        if any(v["shift"][q]!=v["enumerate"][q] for q in ("selected","decision")):
            raise ValueError("Independent enumeration differs")
        for field in ("amount","prior"):
            a,b=(v[tag][field] for tag in ("shift","enumerate"))
            if a!=b and (a is None or b is None or abs(a-b)>1.e-7):
                raise ValueError("Price mismatch")
    return groups


def compare(prefix):
    checks=list(survey())
    save(prefix,"WINDOW",checks)
    groups=audit(checks)
    ok=[v for v in groups.values() if all(r["active"] for r in v.values())]
    print("information sets",len(groups),"complete",len(ok),
          "timeouts",Counter(r["treatment"] for r in checks if not r["active"]))
    for x,y in zip(CONDITIONS,CONDITIONS[1:]):
        diff=[v for v in ok if v[x]["decision"]!=v[y]["decision"]]
        gains=[v[y]["prior"]-v[x]["prior"] for v in ok if v[y]["prior"]!=None and v[x]["prior"]!=None]
        print(x,y,len(diff),"altered group",sum(v[x]["selected"]!=v[y]["selected"] for v in ok),
              "changed prices",sum(abs(v)>1.e-7 for v in gains),max(map(abs,gains),default=None))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("prefix",type=Path)
    opt=a.parse_args()
    compare(opt.prefix)
