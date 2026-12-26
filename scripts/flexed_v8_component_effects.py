"""Ablate precollection, other pending work and post-receipt ordering.

All eight treatments start with the *same* four-view service, hence no
claim that a baseline asked too many questions. Reuse the archived full
arm and both strong program executions. The extra seven controls never
use a service client, image label, assessor or forecast of the active job.
"""
from argparse import ArgumentParser
from itertools import product
from math import factorial
from pathlib import Path
from statistics import mean
import json

from research.flexed_v8.history import digest
from scripts.flexed_v8_matched_slot import (
    scopes,frozen,validate,platform,MATCH,inputs,study,Calendar,candidate,PHASES,save)

WITNESS="926d8f93ee22801d39c992f7f4e86cf8b805d72f717f785a62b1521f98502801"
PARTS=("precollect","advance","reorder")


def programs(source):
    if digest(source)!=WITNESS:
        raise ValueError("Different timing controls")
    return validate([json.loads(line) for line in source.read_text().splitlines()],scopes(frozen()))


def switches(index):
    if type(index) is not int or not 0<=index<=7:
        raise ValueError("Unknown treatment")
    return dict(disable_material=not (index&1),disable_forward=not (index&2),
                schedule_released=bool(index&4))


def run(arms=range(7)):
    clocks=platform()
    arms=tuple(arms)
    for tape in scopes(frozen()):
        n=MATCH[tape["field"]]
        plans,h,_=inputs(n)
        cfg=study(n)
        for i,(bits,phase) in enumerate(product(product((False,True),repeat=4),PHASES)):
            for j in range(len(arms)):
                idx=arms[(i+j)%len(arms)]
                cal=Calendar(clocks,cfg["transfer"]["scene"])
                result=candidate(n,bits,phase,"joint",h,plans["flexed"],tape,cal,extra=switches(idx))
                if (not idx&1 and result["P"] or not idx&2 and result["G"]):
                    raise ValueError("Disabled action was issued")
                yield dict(group=n,mask="".join(str(int(x)) for x in bits),phase=phase,arm=idx,
                     legs=cal.legs,sparse=cal.stats["sparse"],miss=cal.stats["fallbacks"],
                     tape=tape["block"],**result)
        print(tape["block"],flush=True)


def additive(data):
    """Average marginal *time saved* over every component order."""
    if set(data)!=set(range(8)):
        raise ValueError("Need the eight policy costs")
    for j in range(3):
        v=0.
        for m in range(8):
            if m&(1<<j):
                continue
            k=bin(m).count("1")
            v+=(data[m]-data[m+(1<<j)])*factorial(k)*factorial(2-k)/6.
        yield v


def price(r):
    return r["elapsed"]+r.get("cpu_ms",0.)*.001


def join(ref,data):
    ledger={(r["tape"],r["phase"],r["mask"],r["arm"]):r for r in data}
    cases=sorted({k[:3] for k in ref})
    if len(data)!=len(ledger) or set(ledger)!={k+(a,) for k in cases for a in range(7)}:
        raise ValueError("Missing treatment")
    for k in cases:
        shared=ref[k+("joint",)]
        cells=[ledger[k+(m,)] for m in range(7)]+[shared]
        tree=ref[k+("srdrone",)]
        names={"S%d"%i for i in range(1,5)}|{"D%d"%(i+1) for i,x in enumerate(k[-1]) if x=="1"}
        if any(not v["complete"] or v["first_width"]!=4 or set(v["order"].split())!=names
                or v["evidence"]!=len(names) or not 0<v["elapsed"]<=720 or
                v["calls"]!=tree["calls"] or v["travel"]>240. or v["miss"] or v["sparse"] for v in cells):
            raise ValueError("Changed resource support, question count or report")
        durations={i:price(v) for i,v in enumerate(cells)}
        variance=dict(zip(PARTS,additive(durations)))
        if abs(sum(variance.values())-(durations[0]-durations[7]))>.000001:
            raise ValueError("Unaccounted-for effect")
        yield dict(group=shared["group"],mask=shared["mask"],phase=shared["phase"],panel=k[0],
                   count=k[2].count("1"),tree=price(tree),full=durations[7],none=durations[0],
                   difference=price(tree)-durations[7],base_difference=price(tree)-durations[0],
                   changed=int(cells[0]["legs"]!=tree["legs"]),waiting=tree["wait"]-shared["wait"],
                   motion=tree["travel"]-shared["travel"],**variance,
                   remove_P=durations[6]-durations[7],remove_G=durations[5]-durations[7],
                   remove_R=durations[3]-durations[7],P=shared["P"],adopted=shared["adopted_P"],
                   G=shared["G"],expired=sum(v["expired"] for v in cells))


def summary(rows):
    from scripts.flexed_v8_design_support import design
    population=design()
    for group in (82,85):
        tests={"none":lambda r:r["count"]==0,"one":lambda r:r["count"]==1,
               "many":lambda r:r["count"]>=2,"all":lambda r:True}
        for n in range(16):
            tests[format(n,"04b")]=lambda r,b=n:int(r["mask"],2)==b
        tests["design"]=lambda r:True
        for tag,where in tests.items():
            data=[v for v in rows if v["group"]==group and where(v)]
            unique=len(data)
            if tag=="design":
                data=[v for v in data for m in population[group] if m==v["mask"]]
                unique=len({(v["mask"],v["panel"],v["phase"]) for v in data})
            numbers={k:mean(v[k] for v in data) for k in (
                "tree","full","none","difference","base_difference","waiting","motion",*PARTS,
                "remove_P","remove_G","remove_R","P","adopted","G")}
            yield dict(group=group,scope=tag,cells=len(data),distinct=unique,**numbers,
                    different_reference=sum(v["changed"] for v in data),overruns=sum(v["expired"] for v in data))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("controls",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    ref=programs(args.previous)
    if not args.read:
        with args.controls.open("x",encoding="utf-8") as f:
            for r in run():
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    data=[json.loads(line) for line in args.controls.read_text().splitlines()]
    paired=list(join(ref,data))
    save(args.prefix,"EFFECTS",summary(paired))
    print(len(paired),len(data),"max unmatched",max(abs(v["base_difference"]) for v in paired),
          "expirations",sum(v["expired"] for v in paired))
