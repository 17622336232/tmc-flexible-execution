"""Separate first-width, wait and return-order effects on the full warehouse design.

The native seven-task method chose width four for these three tasks. Hold
it fixed for these ablations; turning off a sweep preference would otherwise
also remove its input to pricing the first width. Unmodified estimates and
both original program arms are read intact from the previous studies.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from scripts.flexed_v8_width_control import entry,study,prior,read,BANK,Calendar,replay,PHASES
from scripts.flexed_v8_component_effects import switches,additive,price
from scripts.flexed_v8_preference_control import observed
from scripts.flexed_v8_design_support import design,both,platform,save
from scripts.flexed_v8_split_rehearsal import fixed

SHELVES=(81,83,87)


def cell(n,mask,phase,variant,program,h,clocks):
    grid=Calendar(clocks,"warehouse")
    flags=switches(variant)
    flags.update(return_sweep=bool(variant&4))
    def no_order(*a,**kw):
        return fixed("all-four",*a)
    checks={}
    def watch(events,cam):
        obs=observed(events,cam)
        q,=[r for r in events if r.get("stage")=="grouping"]
        if q["selected"]!="together" or cam.widths[0]!=4 or cam.widths[1:]!=[1]*mask.count("1"):
            raise ValueError("Unmatched request widths")
        checks.update(order=obs["ordered_questions"],used=obs["timely"],changes=obs["release_changes"],
                      initial_order=q.get("return_order",()))
    def go():
        return replay(n,tuple(bit=="1" for bit in mask),phase,"frozen-flexed",program,h,grid,
                      experiment=flags,watch=watch)
    if not variant&4:
        with patch("research.flexed_v8.paired_choice.first_batch",no_order):
            result=go()
    else:
        result=go()
    if (not variant&1 and result["P"] or not variant&2 and result["G"] or
            not variant&4 and (checks["initial_order"] or checks["changes"])):
        raise ValueError("Disabled feature still active")
    return dict(group=n,mask=mask,phase=phase,arm=variant,legs=grid.legs,
                missing=grid.stats["fallbacks"],thin=grid.stats["sparse"],**checks,**result)


def variants(n):
    # Before observing an extreme, not even approaching D is legal;
    # disabling an already unavailable shutter is an identical control.
    return list(range(7)) if n==83 else [0,2,4]


def run(population,only=None):
    clocks=platform()
    bank=read(BANK)
    for n in SHELVES:
        offer=entry(n,"flexed",protocol=study)
        h=prior(n-7,bank)
        codes=[x for x in variants(n) if only is None or x in only]
        for i,(m,p) in enumerate(product(sorted(set(population[n])),PHASES)):
            for j in range(len(codes)):
                yield cell(n,m,p,codes[(j+i)%len(codes)],offer,h,clocks)
        print("checked",n,flush=True)


def rows(ref,records,population):
    book={(x["group"],x["mask"],x["phase"],x["arm"]):x for x in records}
    expected={(n,m,p,i) for n in SHELVES for m,p,i in product(set(population[n]),PHASES,variants(n))}
    if set(book)!=expected or len(book)!=len(records):
        raise ValueError("Missing or duplicate causal intervention")
    for n in SHELVES:
        weights=Counter(population[n])
        for m,p in product(sorted(weights),PHASES):
            key=n,m,p
            a=ref[key+("frozen",)]
            tree=ref[key+("srdrone",)]
            script=ref[key+("typefly",)]
            def get(i):
                if n!=83:
                    i|=1
                    if i!=7:
                        i-=1
                return a if i==7 else book[key+(i,)]
            controls=[get(i) for i in range(8)]
            matched=all(v["complete"] and not v["missing"] and not v["thin"] and v["elapsed"]<=720.
                   and v["travel"]<=240. and v["first_width"]==4 and v["calls"]==2+m.count("1") for
                   v in controls+[tree])
            if not matched or (n!=83 and any(v["P"] for v in controls)):
                raise ValueError("Incompatible controls")
            costs={i:price(v) for i,v in enumerate(controls)}
            parts=list(additive(costs))
            if abs(sum(parts)-costs[0]+costs[7])>.00001:
                raise ValueError("Unexplained difference")
            # No noise or scheduling credit from the two reference programs.
            yield dict(task=n,mask=m,clock=p,mass=weights[m]/(len(population[n])*len(PHASES)),
                    seconds=costs[7],tree=price(tree),script=price(script),zero=costs[0],
                    same_route=controls[0]["legs"]==tree["legs"],
                    extra=price(tree)-costs[0],reference_equal=abs(tree["elapsed"]-controls[0]["elapsed"])<.00001,
                    vs_tree=price(tree)-costs[7],vs_script=price(script)-costs[7],
                    precollect=parts[0],advance=parts[1],order=parts[2],
                    early_off=costs[6]-costs[7],move_off=costs[5]-costs[7],
                    order_off=costs[3]-costs[7],order_only=costs[0]-costs[4],
                    overlap_given_order=costs[4]-costs[7],adoption_possible=float(m[-1]=="1"),
                    blocked_saved=controls[4]["wait"]-a["wait"],
                    added_travel=a["travel"]-controls[4]["travel"],
                    added_photos=a["shots"]-controls[4]["shots"],
                    added_cpu_ms=a.get("cpu_ms",0)-controls[4].get("cpu_ms",0),
                    expired=sum(v.get("expired",0) for v in controls))


def table(cases):
    for n in SHELVES:
        for buckets in ("all","zero-one","several","fourth-due","fourth-not-due"):
            def eligible(m):
                return {"all":True,"zero-one":m.count("1")<2,"several":m.count("1")>=2,
                        "fourth-due":m[-1]=="1","fourth-not-due":m[-1]=="0"}[buckets]
            rs=[r for r in cases if r["task"]==n and eligible(r["mask"])]
            total=sum(r["mass"] for r in rs)
            if buckets=="all" and abs(total-1.)>.000001:
                raise ValueError("Uncovered design")
            keys=("seconds","tree","script","zero","extra","vs_tree","vs_script","precollect","advance",
                  "order","early_off","move_off","order_off","order_only","overlap_given_order",
                  "blocked_saved","added_travel","added_photos","added_cpu_ms")
            values={key:sum(r["mass"]*r[key] for r in rs)/total for key in keys}
            yield dict(task=n,tier=buckets,weight=total,cells=len(rs),**values,
                     different=sum(not r["same_route"] or not r["reference_equal"] for r in rs),
                     any_expired=sum(r["expired"]>0 for r in rs))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("additional",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    a=p.parse_args()
    ref=both(a.additional)
    pop=design()
    if not a.read:
        with a.data.open("x",encoding="utf-8") as f:
            for r in run(pop):
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    effect=list(rows(ref,[json.loads(s) for s in a.data.read_text().splitlines()],pop))
    result=list(table(effect))
    save(a.prefix,"CAUSAL",effect)
    save(a.prefix,"WAREHOUSE",result)
    for v in result:
        if v["tier"]=="all":
            print(v)
