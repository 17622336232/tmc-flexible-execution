"""Offline paired test for typed preferences under the independent order grant.

The only change to the test offer is to spell out its original implied
second order. This is an intervention on a copy, never a new model reply.
"""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
import json
from research.flexed_v8 import paired_choice
from research.flexed_v8.mobile_execution import Loop
from scripts.flexed_v8_row import public_controls
from scripts import flexed_v8_matched_programs as policy
from scripts import flexed_v8_reference_programs as initial
from scripts.flexed_v8_mission_transfer import (lines,digest,read,BASE,identity,ASSIGN,
          tasks,save,programs,original,SimulatedOpening)
from scripts.flexed_v8_integrated_report import controls,compare

LOCK="0aab19aa3f5092fd79c45b6978bfe95d522d7d63b9cfe666020d5189053fa787"


def authorized(text,settings,prompt):
    flags=settings["policy"]
    contract=settings["timing_scope"]
    return bool(contract.instruction_hash==sha256(text.encode()).hexdigest()
        and contract.camera==settings["inspection"] and contract.independent_follow is True
        and contract.parallel is True and contract.defer is True
        and not getattr(contract.camera,"single_target",False)
        and flags.get("typed_guards") is True and flags.get("relation_binding") is True
        and not flags.get("retained_group") and not flags.get("width_preference")
        and "after_survey 可写另一视角的偏好顺序" in prompt)


def checked_offer(n):
    folder=BASE/("row-cross%02d"%n)
    cfg=read(folder/"registration.json")["config"]
    ep=folder/"flexed"
    name="private/robot/model_calls.jsonl"
    if digest(ep/name)!=read(ep/"digests.json")[name]:
        raise ValueError("Unverified opening")
    first=lines(ep/name)[0]
    exposed=public_controls(cfg)
    dummy=SimpleNamespace(timing_scope=exposed["timing_scope"],ledger=None,inspection=exposed["inspection"])
    text=Loop(dummy,None,"flexed",exposed).system
    if (first.get("error") or first["instructions_sha256"]!=sha256(text.encode()).hexdigest()
            or first["input"]["authorized_task"]!=cfg["instruction"]):
        raise ValueError("Different first offer")
    return cfg["instruction"],first["output"],exposed,text


class Prefix(Exception):
    pass


@lru_cache(None)
def order(p,k):
    if p=="old":
        data=original.parameters(87)[k]
        primary=k
        signal=original.signal(k)
    elif p=="fresh":
        data,signal,_=programs(k)
        primary=ASSIGN[k]
    else:
        raise ValueError("Unknown input")
    task,answer,settings,prompt=checked_offer(primary)
    cfg,menu,proposal,clock,places,program=data
    if task!=cfg["instruction"] or answer!=proposal or "after_survey" in proposal["work"]:
        raise ValueError("Incompatible first answer")
    if (menu["flexed"].settings["timing_scope"]!=settings["timing_scope"] or
            menu["flexed"].settings["inspection"]!=settings["inspection"]):
        raise ValueError("An earlier grant cannot be replaced")
    def snapshot(plan,frame,camera,costs,options,scope,*,delayed=False):
        if frame.pending or delayed or frame.at!=plan.order[0] or not plan.follow_implicit:
            raise ValueError("Not the initial undecided offer")
        raise Prefix(plan)
    job=next(tasks((k,)))
    try:
        with patch.object(paired_choice,"first_batch",snapshot):
            (initial.old if p=="old" else initial.new).cell(job)
    except Prefix as witness:
        plan=witness.args[0]
    else:
        raise ValueError("No signed proposed order")
    variant=dict(proposal,work=dict(proposal["work"],after_survey=list(plan.follow)))
    permit=authorized(task,settings,prompt)
    return (cfg,menu,variant,clock,places,program),signal,plan,permit


def cell(item):
    p,key,enabled=item
    k=key[0]
    data,signal,base,permit=order(p,k)
    cfg,menus,offer,*rest=data
    entry=menus["flexed"]
    opt=entry.settings["policy"]
    if not opt["retain_explicit"]:
        raise ValueError("No existing lock on explicit order")
    current=replace(entry,settings=dict(entry.settings,
            policy=dict(opt,retain_explicit=not (enabled and permit))))
    tab={k:(cfg,dict(menus,flexed=current),offer,*rest)}
    evidence={}
    def choose(proposed,*args,**kw):
        if (proposed.order!=base.order or proposed.follow!=base.follow or proposed.follow_implicit
                or proposed.follow_open!=bool(enabled and permit and base.advance and base.delay)):
            raise ValueError("Changed user constraint or implied sequence")
        q=policy.decide(proposed,*args,**kw)
        evidence.update(advisory=proposed.follow_open,reordered=bool(q.get("return_order") and q["changed"]))
        return q
    with patch.object(paired_choice,"first_batch",choose),patch.object(original,"signal",lambda n:signal):
        row=original.trial(key,None,table=tab)
    return dict(row,intervention=p,enabled=enabled,permit=permit,**evidence)
def plan():
    if digest(Path("docs/FLEXED_V8_AUTHORIZED_ORDER.md"))!=LOCK:
        raise ValueError("Unregistered offer change")
    references,_,parent=initial.inputs()
    for n in range(74,81):
        t,a,s,prompt=checked_offer(n)
        if authorized(t,s,prompt):
            raise ValueError("Earlier scope did not authorize optional reordering")
    combined=[]
    for cohort,tasks_ in references.items():
        for i,case in enumerate(tasks_):
            order(cohort,case[0])
            for mode in (bool(i%2),not bool(i%2)):
                combined.append((cohort,case,mode))
    return combined,sha256((parent+LOCK+digest(Path(policy.__file__))+digest(Path(__file__)))
                          .encode()).hexdigest()


def run(target):
    start=perf_counter()
    agenda,fingerprint=plan()
    with get_context("fork").Pool(2) as pool,target.open("x") as f:
        prepare=perf_counter()
        for key,r in zip(agenda,pool.imap(cell,agenda,chunksize=6)):
            if key!=(r["intervention"],identity(r),r["enabled"]) or r["actual_requests"]:
                raise ValueError("Unregistered position")
            print(json.dumps(dict(r,build=fingerprint),allow_nan=False),file=f,flush=True)
    end=perf_counter()
    with Path(str(target)+".times").open("x") as f:
        print(json.dumps(dict(rows=len(agenda),build=fingerprint,sha=digest(target),load=prepare-start,
                   run=end-prepare,wall_s=end-start)),file=f)


def inspect(target,prefix):
    jobs,build=plan()
    raw=lines(target)
    stamp=lines(Path(str(target)+".times"))
    if (stamp[0]["sha"]!=digest(target) or any(r["build"]!=build for r in raw)
          or [(r["intervention"],identity(r),r["enabled"]) for r in raw]!=jobs):
        raise ValueError("Incorrect grouping")
    print("unsuccessful",len([x for x in raw if not x["complete"]]))
    out=[]
    changed=[]
    for p in initial.SECTIONS:
        rows=[r for r in raw if r["intervention"]==p]
        for m in (False,True):
            v=[r for r in rows if r["enabled"]==m]
            c=list(controls(v,schedule=lambda:[j for q,j,mode in jobs if q==p and mode==m]))
            print(p,m,"irreproducible",sum(r["without_overrun"]>1 for r in c))
        def pairs():
            return (r if r["enabled"] else dict(r,arm="fixed") for r in rows)
        for r in compare(list(pairs()),modes=("flexed","fixed"),reverse=()):
            if r["weight"]=="design" and (r["task"]==0 or r["clock"]=="all"):
                out.append(dict(period=p,**r))
                if r["arm"]=="fixed" and r["clock"]=="all":
                    print(p,r["task"],r["rows"],round(r["total_s"],2),round(r["savings"],2))
        for n in sorted({r["task"] for r in rows}):
            sides=[{identity(r):r for r in rows if r["task"]==n and r["enabled"]==m}
                      for m in (True,False)]
            a,b=sides
            if set(a)!=set(b):
                raise ValueError("Lost one comparison")
            def tally(d,k):
                return sum(v.get(k,0) for v in d.values())
            changed.append(dict(period=p,task=n,rows=len(a),granted=tally(a,"permit"),
                 open=tally(a,"advisory"),reordered=tally(a,"reordered"),closed=tally(b,"advisory"),
                 observed=sum(a[k].get("observed")!=b[k].get("observed") for k in a),
                 overrun=tally(a,"clipped")+tally(b,"clipped")))
    save(prefix,"TABLE",out)
    save(prefix,"ACTION",changed)
    save(prefix,"RUNTIME",stamp)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--read",type=Path)
    args=p.parse_args()
    if args.read:
        inspect(args.target,args.read)
    else:
        run(args.target)
