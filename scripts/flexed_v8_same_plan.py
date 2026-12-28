"""Matched plan study. Does V8 still help once GPT chose the same primary survey?

One sealed behavior tree is the only plan source for either paired arm.
This is a mechanism experiment, not another result of a native four-way run.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8.connection import SimulatedOpening
from scripts import flexed_v8_plan_bridge as bridge
from scripts import flexed_v8_chronology as prior
from scripts.flexed_v8_chronology import (trials,secondary,first,PERIODS,save,
                                          checked_write,compare,controls)
from scripts.flexed_v8_entry_pace import opening
from scripts.flexed_v8_mission_protocol import BASE,read,digest
from scripts.flexed_v8_stage_bank import root,lines

STUDY=Path("docs/FLEXED_V8_SAME_PLAN.md")
LOCK="d5978689718018a8b78c86b6043379a4f136a59a877985f90ae537824b3baaea"
VERSIONS=("bound","augmented")
PAIRED=("flexed","bound","srdrone","typefly")


@lru_cache(None)
def load(cutoff,task):
    if cutoff==80:
        data=trials.parameters(80)[task]
        d=root(task)
        origin=task
    elif cutoff==87:
        data=secondary.programs(task)[0]
        origin=secondary.ASSIGN[task]
        d=BASE/secondary.study(origin)["id"]
    else:
        raise ValueError("Different historical population")
    cfg,available,_,body,end,programs=data
    folder=d/"srdrone"
    name="private/robot/model_calls.jsonl"
    if digest(folder/name)!=read(folder/"digests.json")[name]:
        raise ValueError("Unverified initial service")
    start=lines(folder/name)[0]
    if (start.get("error") or start["input"]["authorized_task"]!=cfg["instruction"]
            or set(start["output"])!={"xml"}):
        raise ValueError("Wrong initial response")
    # Public permission must agree for all comparisons. Only the SRDrone
    # first reply and its TLS can cross this boundary, not the V8 reply.
    scope=available["srdrone"].settings["timing_scope"]
    menus={}
    for mode in ("flexed","unchanged"):
        menu=available[mode]
        if scope!=menu.settings["timing_scope"]:
            raise ValueError("Changed delegation")
        # Preserve the initial Probe exactly. No decision to split it.
        opt=dict(menu.settings["policy"],two_way_width=False)
        menus[mode]=replace(menu,settings=dict(menu.settings,policy=opt))
    return cfg,menus,body,end,programs["srdrone"],SimulatedOpening(opening(start)[1]),scope,origin


@lru_cache(None)
def controls_by_position(cut):
    return {trials.identity(r):r for r in prior.context(cut)[1]
            if r["arm"] in ("srdrone","typefly")}


def build():
    if digest(STUDY)!=LOCK:
        raise ValueError("Changed same-plan protocol")
    return sha256((prior.build()+LOCK+digest(Path(__file__))+digest(Path(bridge.__file__))).encode()).hexdigest()


def agenda():
    for cut in PERIODS:
        for i,job in enumerate(prior.context(cut)[2]):
            load(cut,job[0])
            for u in range(2):
                yield cut,job,VERSIONS[(i+u)%2]


def row(item):
    cut,job,variant=item
    n=job[0]
    peers=controls_by_position(cut)
    original=peers[job[:-1]+("srdrone",)]
    cfg,menus,body,end,tree,signal,scope,origin=load(cut,n)
    started=perf_counter()
    offer=bridge.convert(tree,cfg["instruction"],scope)
    charge=perf_counter()-started
    if not offer:
        r=dict(original)
        moved=False
    else:
        method="flexed" if variant=="augmented" else "unchanged"
        # No search of the recorded outcomes. The experimental task is
        # evaluated on exactly the same visibility conditions as its peers.
        table={n:(cfg,menus,offer,body,end,{})}
        def current(t):
            if t!=n:
                raise ValueError("Cannot use another first turn")
            return signal
        with patch.object(trials,"signal",current):
            r=trials.trial(job[:-1]+(method,),None,table=table)
        moved=True
    if r["actual_requests"] or trials.identity(r)[:-1]!=job[:-1]:
        raise ValueError("Different procedure")
    if r["complete"]:
        # The converter is synchronous before the first move. Its cost
        # cannot be hidden under a yet-to-be-dispatched observation.
        r.update(elapsed=r["elapsed"]+charge,cpu_ms=(r.get("cpu_ms") or 0.)+charge*1000)
        if charge>.040 or r["elapsed"]>720:
            r.update(complete=False,reason="bridge-overrun")
        elif moved and (not r.get("reviewed") or r["observed"][0]!=offer["work"]["sweep"]
                        or r["legs"][-1]!="H" or r["calls"]>14 or r["travel"]>240):
            r.update(complete=False,reason="changed-front-or-terminal")
    return dict(r,arm="flexed" if variant=="augmented" else "bound",
             cut=cut,transferred=moved,opening=origin,variant=variant,adapt_s=charge)


def run(path,workers):
    start=perf_counter()
    tasks=list(agenda())
    tag=build()
    for cut in PERIODS:
        controls_by_position(cut)
    loaded=perf_counter()
    with path.open("x") as out,get_context("fork").Pool(workers) as pool:
        for x in pool.imap(row,tasks,chunksize=5):
            print(json.dumps(dict(x,tag=tag),allow_nan=False),file=out,flush=True)
    checked_write(Path(str(path)+".times"),dict(hash=digest(path),tag=tag,positions=len(tasks),
                  elapsed_s=perf_counter()-start,setup_s=loaded-start,workers=workers,requests=0))


def match(a,b):
    if not a["complete"] or not b["complete"]:
        return "incomplete"
    if a["observed"]!=b["observed"] or a["calls"]!=b["calls"]:
        return "different-questions"
    if a["legs"]!=b["legs"] or a["shots"]!=b["shots"]:
        return "different-actions"
    return "equal"


def analyze(path,prefix):
    tasks=list(agenda())
    all_rows=lines(path)
    meta,=lines(Path(str(path)+".times"))
    tag=build()
    if (digest(path)!=meta["hash"] or meta["tag"]!=tag or
        [(r["cut"],trials.identity(r)[:-1]+("flexed",),r["variant"]) for r in all_rows]!=tasks
        or any(x["tag"]!=tag or x["actual_requests"] for x in all_rows)):
        raise ValueError("Changed exposure or coverage")
    coverage=Counter()
    result=[]
    for cut in PERIODS:
        rows=[r for r in all_rows if r["cut"]==cut]
        targets=prior.context(cut)[2]
        peers=controls_by_position(cut)
        for mode in VERSIONS:
            chosen=[r for r in rows if r["variant"]==mode]
            arm="flexed" if mode=="augmented" else "bound"
            expected=[x[:-1]+(arm,) for x in targets]
            chosen2=[dict(v,decisions_live=v.get("decisions_live",[])) for v in chosen]
            if any(x["without_overrun"]>1 for x in controls(chosen2,schedule=lambda:expected,
                                                          treatments={})):
                raise ValueError("Pre-observation leakage")
            for v in chosen:
                b=peers[trials.identity(v)[:-1]+("srdrone",)]
                coverage[cut,v["opening"],v["transferred"],mode,match(v,b),
                         v.get("reason","") if not v["complete"] else ""]+=1
        for scope in ("all","matched-contracts"):
            items=[r for r in rows if scope=="all" or r["transferred"]]
            indexes={trials.identity(r)[:-1] for r in items}
            ref=[r for k,r in peers.items() if k[:-1] in indexes]
            if len(ref)!=len(items) or len(items)!=2*len(indexes):
                raise ValueError("Unequal comparison")
            for stat in compare(items+ref,modes=PAIRED,reverse=(),treatments={}):
                if stat["weight"]=="design" and (stat["clock"]=="all" or not stat["task"]):
                    # Internal compare() uses the name flexed for the tested
                    # arm. Label the same-source treatment unambiguously.
                    name="tree-plus-schedule" if stat["arm"]=="flexed" else stat["arm"]
                    result.append(dict(stat,cut=cut,population=scope,arm=name))
                    if not stat["task"] and stat["clock"]=="all":
                        print(cut,scope,name,round(stat["total_s"],2),stat["delivered"],
                              stat["clipped"],stat["actual_P"],stat["adopted"])
    keys=("cut","opening","supported","arm","match","reason")
    save(prefix,"CHECKS",[dict(zip(keys,k),cells=v) for k,v in coverage.items()])
    save(prefix,"STUDY",result)
    save(prefix,"SPEED",[meta])


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("path",type=Path)
    a.add_argument("--read",type=Path)
    a.add_argument("--workers",type=int,default=3,choices=(1,2,3))
    cfg=a.parse_args()
    if cfg.read:
        analyze(cfg.path,cfg.read)
    else:
        run(cfg.path,cfg.workers)
