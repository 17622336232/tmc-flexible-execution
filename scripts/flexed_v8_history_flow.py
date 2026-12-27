"""Evaluate the complete next cohort with a single chronological cutoff.

Compare against the frozen paper programs and fixed decisions on the same
clocks. A paired observation from this cohort is never added to the prior.
"""
from argparse import ArgumentParser
import gc
from time import perf_counter
from pathlib import Path
from statistics import mean
from itertools import islice
import json

from scripts.flexed_v8_recovered_clocks import changes,recover,filled,save,GROUPS
from scripts.flexed_v8_notice_history import replacements,snapshots,LOCK,digest
from scripts.flexed_v8_bundle_results import (plans,read,check,key,PHASES,panel,design,lines,Counter)
from scripts.flexed_v8_bundle_control import one,jobs
from scripts.flexed_v8_mixed_compare import problem
from scripts.flexed_v8_notice_effect import EXISTING


def prior():
    if digest(Path("docs/FLEXED_V8_NOTICE_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed historical receiver")
    # Stop the generator BEFORE opening the target panel. settled() verifies
    # registration and accounting seals only, separate from the price bank.
    stage,bank=next(islice(snapshots(),1,2))
    if stage!="before-second":
        raise ValueError("Unexpected evidence cutoff")
    updates,_=replacements(bank)
    before=changes(bank,updates,"checked")
    return recover(before)[0]


def installed(n,params,*,stress=True):
    src,places,opt,papers=problem(n,params)
    return src,places,dict(opt,verify_remaining=True,reference_stress=stress),papers


def compare_policies(prefix,configs,changed,*,diagnostic=False):
    """Interleave only changed decisions under identical task and response clocks."""
    path=prefix.with_suffix(".jsonl")
    if not diagnostic:
        plans_by_arm=next(iter(configs.values()))
        trials=[j for j in jobs(plans_by_arm) if j[0] in changed and j[4]=="automatic"]
        with path.open("x") as out:
            for i,(n,m,f,t,arm) in enumerate(trials):
                keys=list(configs)
                if i%2:
                    keys.reverse()
                for name in keys:
                    try:
                        r=one(configs[name][n],m,f,t,arm)
                    except (ValueError,AssertionError,RuntimeError,KeyError) as e:
                        r=dict(mask=m,phase=t,complete=False,reason=type(e).__name__,error=str(e)[:180])
                    print(json.dumps(dict(r,task=n,fixture=f,arm=arm,treatment=name),
                                      allow_nan=False),file=out,flush=True)
    # Evaluator records are materialized only after the last flight.
    old=read(EXISTING,plans())
    check(old)
    anchor={k:r for k,r in old.items() if k[0] in changed}
    recorded=lines(path)
    if {v["treatment"] for v in recorded}!=set(configs):
        raise ValueError("Different interventions")
    verified={}
    for label in configs:
        verified[label]=paired(anchor,[r for r in recorded if r["treatment"]==label])
    return old,verified


def isolate(prefix,diagnostic=False):
    from scripts.flexed_v8_notice_history import price
    cfg=filled()
    cfg[0]=prior()
    designs={}
    choices=[]
    for enabled in (False,True):
        label="on" if enabled else "off"
        designs[label]={n:installed(n,cfg,stress=enabled) for n in GROUPS}
        for n in GROUPS:
            flags=dict(reference_stress=enabled,count_matched_tail=True,worst_tail_fallback=True)
            choices.append(dict(task=n,treatment=label,**price(n,cfg[0],cfg[1],flags=flags)))
    changed={n for n in GROUPS if len({v["width"] for v in choices if v["task"]==n})>1}
    save(prefix,"DECISIONS",choices)
    if not changed:
        return
    print("Interleaved complete schedules",sorted(changed),flush=True)
    old,trials=compare_policies(prefix,designs,changed,diagnostic=diagnostic)
    table=[]
    for label,result in trials.items():
        expected={v["task"]:v["width"] for v in choices if v["treatment"]==label}
        if any(v["width"]!=expected[v["task"]] or v["clipped"] for v in result.values()):
            raise ValueError("Prior not reproduced or CPU timeout")
        table.extend(dict(treatment=label,**r) for r in summary(old,result))
    save(prefix,"TOGGLE",table)


def run(path):
    # An execution process needs settings, earlier prices and the simulation
    # key. Never materialize the evaluator's archive inside a dispatch loop.
    params=filled()
    params[0]=prior()
    arms={n:installed(n,params) for n in GROUPS}
    schedule=[v for v in jobs(arms) if v[4]=="automatic"]
    pauses=[]
    stamp=[]
    def observe(phase,info):
        if phase=="start":
            stamp.append(perf_counter())
        elif stamp:
            pauses.append((info["generation"],1000*(perf_counter()-stamp.pop())))
    gc.callbacks.append(observe)
    try:
        with path.open("x") as out:
            for n,m,f,t,arm in schedule:
                pauses.clear()
                try:
                    r=one(arms[n],m,f,t,arm)
                except (ValueError,AssertionError,RuntimeError,KeyError) as e:
                    r=dict(mask=m,phase=t,complete=False,reason=type(e).__name__,error=str(e)[:180])
                print(json.dumps(dict(r,task=n,fixture=f,arm=arm,collector=list(pauses)),
                      allow_nan=False),file=out,flush=True)
    finally:
        gc.callbacks.remove(observe)


def paired(anchor,rows,*,first=False):
    latest={key(v):v for v in rows}
    if len(latest)!=len(rows) or set(latest)!={k for k in anchor if k[4]=="automatic"}:
        raise ValueError("Incomplete chronological comparison")
    # Independently recompute the no-peeking and completion checks under
    # this deployment. Any *earlier* width is allowed, not prescribed.
    from scripts.flexed_v8_bundle_results import prefix_check
    visible={}
    initial={}
    for k,v in latest.items():
        n,m,f,t,_=k
        r=anchor[k]
        if (not v["complete"] or v["thin"] or v["missing"] or not v["reviewed"] or v.get("supported")
                or v["legs"][-1]!="H" or v["elapsed"]>720 or v["calls"]>14
                or r.get("reported")!=v.get("reported") or v["fields"]!=r["fields"]):
            raise ValueError(("Changed task evidence",k))
        if first and v["clipped"]:
            # Preserve the original timing fallback as a separate,
            # unresolved prefix. Never use it to certify invariance.
            prefix_check(v,{})
        else:
            prefix_check(v,visible)
        if not v["clipped"] and initial.setdefault(n,v["width"])!=v["width"]:
            raise ValueError("A future read changed the primary offer")
    return latest


def summary(old,latest):
    for n,space in design().items():
        if not any(k[0]==n for k in latest):
            continue
        for phase in ("all",*PHASES):
            cases=[k for k in latest if k[0]==n and phase in ("all",k[3])]
            def avg(fn):
                weights=[space.count(k[1]) for k in cases]
                return sum(fn(k)*w for k,w in zip(cases,weights))/sum(weights)
            def cost(q):
                return avg(lambda k:latest[k][q])
            def base(arm):
                return avg(lambda k:panel(old,k[:4],arm)["elapsed"])
            gain=lambda arm:base(arm)-cost("elapsed")
            yield dict(task=n,phase=phase,distinct=len(cases),first=cost("width"),
                  updated=cost("elapsed"),frozen=base("automatic"),gain=gain("automatic"),
                  before_wait=avg(lambda k:old[k]["wait"]),wait=cost("wait"),movement=cost("travel"),
                  requests=cost("calls"),previous_calls=avg(lambda k:old[k]["calls"]),
                  vs_srdrone=gain("srdrone"),vs_typefly=gain("typefly"),vs_strong=gain("reverse-srdrone"),
                  vs_whole=gain("whole"),P=cost("P"),G=cost("G"),used=cost("used"),
                  cpu_ms=cost("cpu_ms"),clipped=cost("clipped"))


def aggregate(table,*,exclude=None):
    for t in ("all",*PHASES):
        rows=[x for x in table if x["phase"]==t and x["task"]!=exclude]
        keys=[k for k in rows[0] if k not in ("task","phase","distinct","first")]
        yield dict(clock=t,omitted=exclude,count=len(rows),**{q:mean(v[q] for v in rows) for q in keys},
                   wins_tree=sum(r["vs_srdrone"]>.05 for r in rows),
                   wins_strong=sum(r["vs_strong"]>.05 for r in rows),
                   wins_script=sum(r["vs_typefly"]>.05 for r in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--isolate",action="store_true")
    args=p.parse_args()
    if args.isolate:
        isolate(args.prefix,args.read)
        raise SystemExit
    out=args.prefix.with_suffix(".jsonl")
    if not args.read:
        run(out)
    from research.flexed_v8.history import digest
    first=digest(out)=="f61706267184d0415c244738bbc673041f10b58f71c5fb8418b136d002240647"
    old=read(EXISTING,plans())
    check(old)
    result=paired(old,lines(out),first=first)
    table=list(summary(old,result))
    save(args.prefix,"TASKS",table)
    save(args.prefix,"TOTAL",aggregate(table))
    save(args.prefix,"OMIT",(next(aggregate(table,exclude=n)) for n in GROUPS))
    print("Complete",len(result),"budget misses",sum(q["clipped"] for q in result.values()))
    print({r["task"]:r["first"] for r in table if r["phase"]=="all"})
