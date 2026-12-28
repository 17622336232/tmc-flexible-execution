"""Chronologically bounded development. No ground truth, new GPT calls or paid service.

Only submitted observation programs and their first replies enter a policy.
Prices, decisions, proposals, failure states and caps are evaluated before
the next event under the same interface as the archived four-way trial.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import paired_choice
from scripts import flexed_v8_supported_cost as strategy
from scripts import flexed_v8_prefix_evidence as evidence
from scripts import flexed_v8_mission_transfer as secondary
from scripts import flexed_v8_integrated_trials as trials
from scripts import flexed_v8_fast_missions as first
from scripts.flexed_v8_integrated_report import controls,REVERSE,compare
from scripts.flexed_v8_mission_lab import checked_write
from scripts.flexed_v8_reference_programs import TRANSFERS
from scripts.flexed_v8_context_measure import save

SCOPE=Path("docs/FLEXED_V8_CHRONOLOGY.md")
LOCK="215eeaeef6e4c767ac138277ba91bc7839493211911661c0ea80d44e2fc6af92"
PERIODS=(80,87)
PRICES=("independent","empirical")
ARMS=("flexed","prior","srdrone","typefly","unchanged")


def before(cut,series):
    marks={}
    if not series or cut not in PERIODS or any(evidence.FULL[int(r["block"].split("-")[-1])]>cut
                                                for r in series):
        raise ValueError("A later-position study cannot inform this policy")
    for n,_,field,block,x,c in evidence.incomplete(series):
        k=evidence.key(field,block,x)
        if n>cut or k in marks:
            raise ValueError("Changed recovery support")
        marks[k]=evidence.Cut(c.valid,c.exact,c.reason)
    return marks


@lru_cache(None)
def context(cut):
    if first.digest(SCOPE)!=LOCK or cut not in PERIODS:
        raise ValueError("Unknown protocol")
    if cut==80:
        rows=first.reference(first.GRID)
        primary=trials.parameters(80)
        schedule=trials.jobs
        studies=list(trials.GROUPS)
        if min(studies)<=cut:
            raise ValueError("Not a later opening")
        priors=[primary[n][1]["flexed"].history for n in studies]
    else:
        path=first.HOME/"schedules01.jsonl"
        keys,absent=secondary.supported()
        if set(keys)!={83,86} or set(absent)!={85} or first.digest(path)!=TRANSFERS:
            raise ValueError("Unknown opening eligibility")
        if min(secondary.ASSIGN[k] for k in keys)<=cut:
            raise ValueError("Not a later opening")
        priors=[secondary.programs(k)[0][1]["flexed"].history for k in keys]
        rows=secondary.lines(path)
        schedule=lambda:secondary.tasks(keys)
    first_set=priors[0]["first_streams"]["series"]
    if any(h["first_streams"]["series"]!=first_set for h in priors[1:]):
        raise ValueError("The policy histories do not agree")
    checks=list(controls(rows,schedule=schedule))
    if any(r["without_overrun"]>1 for r in checks):
        raise ValueError("Initial decision changed before visibility")
    peers=[dict(x,arm="prior") if x["arm"]=="flexed" else x
           for x in rows if x["arm"] in ("flexed",*ARMS[2:],*REVERSE)]
    places=[trials.identity(x)[:-1]+("flexed",) for x in rows if x["arm"]=="flexed"]
    if len(places)!=(490 if cut==80 else 160) or len(set(places))!=len(places):
        raise ValueError("Incomplete deployment grid")
    return before(cut,first_set),peers,places


def build():
    # Full regression fingerprint, independent of per-process timer overhead.
    key=[LOCK,first.cache_key(),TRANSFERS,evidence.PACK_HASH]
    dependency=(__file__,strategy.__file__,strategy.prior.__file__,evidence.__file__,
                strategy.prior.programs.__file__,secondary.__file__)
    return sha256("".join(key+[first.digest(Path(k)) for k in dependency]).encode()).hexdigest()


def tasks():
    for cut in PERIODS:
        for i,job in enumerate(context(cut)[2]):
            for j in range(len(PRICES)):
                yield cut,PRICES[(j+i)%len(PRICES)],job


def evaluate(item):
    cutoff,variant,position=item
    cuts=context(cutoff)[0]
    decisions=[]
    def selected(*a,**kw):
        v=strategy.decide(*a,cuts=cuts,strict=variant=="independent",**kw)
        decisions.append(dict(reason=v["why"],width=v["selected"],limit=v["compute_s"],
                 changed=v["changed"],risk=v.get("receipt_risk",{}).get("upper"),
                 support=v.get("blocks")))
        return v
    with patch.object(paired_choice,"first_batch",selected):
        r=trials.trial(position,None,table=trials.parameters(80)) if cutoff==80 else secondary.cell(position)
    if len(decisions)>1 or r["actual_requests"] or trials.identity(r)!=position:
        raise ValueError("Different plan or real request")
    return dict(r,cutoff=cutoff,variant=variant,selection=decisions[0] if decisions else {})


def run(path,workers=3):
    start=perf_counter()
    todo=list(tasks())
    key=build()
    begin=perf_counter()
    with path.open("x") as f,get_context("fork").Pool(workers) as pool:
        for r in pool.imap(evaluate,todo,chunksize=5):
            print(json.dumps(dict(r,signature=key),allow_nan=False),file=f,flush=True)
    checked_write(Path(str(path)+".times"),dict(build=key,sha=first.digest(path),workers=workers,
        elapsed_s=perf_counter()-start,setup_s=begin-start,requested=len(todo),requests=0))
    print("offline",len(todo),round(perf_counter()-start,2),flush=True)


def report(path,out):
    tasks_in=list(tasks())
    rows=secondary.lines(path)
    meta,=secondary.lines(Path(str(path)+".times"))
    if ([(r["cutoff"],r["variant"],trials.identity(r)) for r in rows]!=tasks_in
            or meta["sha"]!=first.digest(path) or meta["build"]!=build()
            or any(r["signature"]!=meta["build"] for r in rows)):
        raise ValueError("Unmatched batch")
    decisions=Counter()
    results=[]
    for cut in PERIODS:
        _,peers,positions=context(cut)
        for v in PRICES:
            chosen=[r for r in rows if r["cutoff"]==cut and r["variant"]==v]
            checked=list(controls(chosen,schedule=lambda:positions))
            if any(x["without_overrun"]>1 for x in checked):
                raise ValueError("Information leak in the first observation")
            for r in chosen:
                q=r["selection"]
                decisions[cut,v,r["task"],q.get("reason"),q.get("width"),q.get("support"),
                          q.get("changed"),r["complete"]]+=1
            for s in compare(chosen+peers,modes=ARMS,reverse=REVERSE if cut==80 else ()):
                if s["weight"]=="design":
                    results.append(dict(s,cut=cut,variant=v))
                    if s["task"]==0 and s["clock"]=="all":
                        print(cut,v,s["arm"],s["delivered"],round(s["total_s"],2),
                              round(s["faster"],3),s["clipped"])
    save(out,"OVERVIEW",[v for v in results if not v["task"] or v["clock"]=="all"])
    fields=("cut","variant","task","reason","width","support","changed","complete")
    save(out,"CHOICES",[dict(zip(fields,k),positions=v)for k,v in decisions.items()])
    save(out,"WALL",[meta])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--read",type=Path)
    args=parser.parse_args()
    if args.read:
        report(args.path,args.read)
    else:
        run(args.path)
