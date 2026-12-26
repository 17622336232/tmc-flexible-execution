"""Strengthened *diagnostic* arms on the original interpreters.

Reverse only a block of independent probe guards following the same full
primary read. A differently shaped program stays unedited. Two additional
clocked controls use the common actuator with fixed decisions and all the
same live gates. No client, success oracle or learned action prices.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
import xml.etree.ElementTree as ET

from scripts.flexed_v8_width_control import (entry,study,controls,prior,read,BANK,Calendar,
    replay,PHASES,engine,paper,calibrate,mission_costs)
from scripts.flexed_v8_design_support import design,both,platform,save,GROUPS
from scripts.flexed_v8_preference_control import observed
from scripts.flexed_v8_component_effects import price
from scripts.flexed_v8_split_rehearsal import fixed
from research.flexed_v8.conditional_choice import select
from research.flexed_v8.dual_sensor import opposite


def tree_order(original):
    """Check every port, condition and terminal. Never permute arbitrary XML."""
    def same(leaf,tag,name=None):
        return (leaf.tag==tag and not len(leaf)
             and leaf.attrib==({} if name is None else {"name":name}))
    if original.tag!="Sequence" or original.attrib:
        return None
    chain=deepcopy(original)
    # A single, complete all-view probe followed only by unary independent tests.
    probes=[(i,q) for i,q in enumerate(chain) if q.tag=="Probe"]
    if len(probes)!=1:
        return None
    n,q=probes[0]
    sites=q.attrib.get("name","").split("|")
    if (not 2<=n<=4 or len(sites)!=n or len(set(sites))!=n or len(chain)!=2*n+3
            or not same(q,"Probe","|".join(sites))
            or not same(chain[-2],"Goto","H") or not same(chain[-1],"Submit")
            or not all(k in {"S1","S2","S3","S4"} and same(chain[i],"Visit",k)
                       for i,k in enumerate(sites))):
        return None
    guards={}
    for node in chain[n+1:-2]:
        if (node.tag!="Fallback" or node.attrib or len(node)!=2 or node[0].tag!="Inverter"
                or node[0].attrib or len(node[0])!=1):
            return None
        k=node[0][0].attrib.get("name")
        if (k not in sites or k in guards or not same(node[0][0],"Visible",k)
                or not same(node[1],"Inspect",opposite(k))):
            return None
        guards[k]=node
    chain[n+1:-2]=[guards[k] for k in reversed(sites)]
    return chain if ET.tostring(chain)!=ET.tostring(original) else None


def script_order(original):
    """Keep the actual streamed first statement and the entire service order."""
    program,lead=original
    if len(program)<7 or len(program)%2==0:
        return None
    n=(len(program)-3)//2
    if not 2<=n<=4:
        return None
    sites=[cmd[3:-3] for cmd in program[:n]]
    if (len(set(sites))!=n or any(k not in {"S1","S2","S3","S4"}
          or cmd!="v('%s');"%k for k,cmd in zip(sites,program))
          or program[n]!="p('%s');"%"|".join(sites)
          or program[-2:]!=["g('H');","s();"]):
        return None
    guards=["?iv('%s')==True{i('%s');}"%(k,opposite(k)) for k in reversed(sites)]
    if sorted(guards)!=sorted(program[n+1:-2]) or guards==program[n+1:-2]:
        return None
    return program[:n+1]+guards+program[-2:],lead


def forced(plan,frame,schema,costs,opt,scope,*,delayed=False):
    if not plan.follow_open or plan.combine_follow or set(plan.order)!={opposite(k) for k in plan.follow}:
        raise ValueError("Order not adjustable")
    t=perf_counter()
    target=tuple(opposite(k) for k in reversed(plan.order))
    choice=fixed("all-four",replace(plan,follow=target),frame,schema,costs,opt,scope)
    return dict(choice,return_order=target,compute_s=perf_counter()-t)


def fixed_actions(n,bits,phase,arm,offer,h,cal):
    # Use the same move/recovery/shutter and *actual* acceptance path as the
    # method. P has fixed priority over G. Do not let the learned receipt
    # scheduler or a second move change the deterministic policy.
    findings={}
    def watch(log,cam):
        obs=observed(log,cam)
        q,=[v for v in log if v.get("stage")=="grouping"]
        if (q["selected"]!="together" or cam.widths!=[4]+[1]*sum(bits)
                or obs["release_changes"] or not q["proof"]["ok"]):
            raise ValueError("Changed fixed comparison")
        findings.update(order=obs["ordered_questions"],used=obs["timely"],
                  adopted=obs["adopted"],back=q["return_order"])
    def priority(plan,facts,later,frame,schema,costs,opt,*args,**kwargs):
        options=dict(opt,disable_experience=True,disable_second_leg=True)
        return select(plan,facts,later,frame,schema,costs,options,*args,**kwargs)
    with patch("research.flexed_v8.paired_choice.first_batch",forced),patch(
            "research.flexed_v8.material_execution.select",priority):
        row=replay(n,bits,phase,"frozen-flexed",offer,h,cal,watch=watch,
                  experiment=dict(schedule_released=False,disable_material=arm=="required"))
    if row["P"] and arm=="required":
        raise ValueError("An optional early image was taken")
    return dict(row,**findings)


def panels(tasks):
    for n in tasks:
        cfg=study(n)
        plans={a:entry(n,a,protocol=study) for a in ("srdrone","typefly","flexed")}
        arms={}
        scope=cfg["execution_scope"]
        if scope["combine"] and scope["defer"]:
            for k,f in (("srdrone",tree_order),("typefly",script_order)):
                variant=f(plans[k])
                if variant is not None:
                    arms[k]=variant
        if cfg["transfer"].get("scope")!="one" and all(scope[k] for k in ("parallel","combine","defer")):
            arms["required"]=plans["flexed"]
            sensor=controls(cfg)["inspection"]
            if getattr(sensor,"precollect",False) or getattr(sensor,"pair_sources",False):
                arms["opportunistic"]=plans["flexed"]
        yield n,cfg,arms


def run(mix,retained=()):
    clocks=platform()
    seen={(v["group"],v["mask"],v["phase"],v["arm"]) for v in retained}
    yield from retained
    proc=engine()
    try:
        for n,cfg,arms in panels(mix):
            h=prior(n-7,read(BANK))
            flight=calibrate(cfg,mission_costs(cfg,h),None)
            for mask,phase in product(sorted(set(mix[n])),PHASES):
                bits=tuple(b=="1" for b in mask)
                for arm,program in arms.items():
                    if (n,mask,phase,arm) in seen:
                        continue
                    cal=Calendar(clocks,cfg["transfer"]["scene"])
                    if arm in ("srdrone","typefly"):
                        result=paper(n,arm,bits,phase,program,proc,flight,None,protocol=study,
                                     rules=controls,install=cal.install)
                    else:
                        result=fixed_actions(n,bits,phase,arm,program,h,cal)
                    yield dict(group=n,mask=mask,phase=phase,arm=arm,legs=cal.legs,
                               missing=cal.stats["fallbacks"],thin=cal.stats["sparse"],**result)
            print("checked",n,list(arms),flush=True)
    finally:
        proc.close()


def validate(raw,ref,mix):
    tested={n:set(arms) for n,cfg,arms in panels(mix)}
    book={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in raw}
    required={(n,m,p,a) for n in mix for m,p,a in product(set(mix[n]),PHASES,tested[n])}
    if len(book)!=len(raw) or set(book)!=required:
        raise ValueError("Unmatched replay positions")
    for (n,m,p,a),v in book.items():
        if (not v["complete"] or v["missing"] or v["thin"] or not 0<v["elapsed"]<=720
                or not 0<v["travel"]<=240. or v["first_width"]!=4 or v["calls"]!=2+m.count("1")
                or v["legs"][-1][-1]!="H"):
            raise ValueError("Unsupported flight")
        if a in ("srdrone","typefly"):
            old=ref[n,m,p,a]
            if (v["shots"]!=old["shots"] or v["calls"]!=old["calls"]
                    or abs(v["overlap"]-old["overlap"])>.00001
                    or abs(v["wait"]-old["wait"])>.00001):
                raise ValueError("Additional work or lost streaming")
        elif (v["adopted"]!=4+m.count("1") or list(v["back"])!=["D4","D3","D2","D1"]
              or v["order"].split()!=["S1","S2","S3","S4"]+["D"+str(i+1)
                          for i in reversed(range(4)) if m[i]=="1"]):
            raise ValueError("The fixed sweep changed")
    return book,tested


def compare(raw,ref,mix):
    book,tested=validate(raw,ref,mix)
    for n in mix:
        for arm in ("srdrone","typefly","required","opportunistic"):
            adjusted=arm in tested[n]
            if arm=="opportunistic" and not adjusted and "required" not in tested[n]:
                continue
            if arm=="required" and not adjusted:
                continue
            def pair(key):
                if adjusted:
                    return book[key+(arm,)]
                if arm=="opportunistic":
                    return book[key+("required",)]
                return ref[key+(arm,)]
            for phase in ("all",*PHASES):
                cells=[(n,m,p) for m,p in product(mix[n],PHASES) if phase in ("all",p)]
                def avg(fn):
                    return mean(fn(pair(k),ref[k+("frozen",)]) for k in cells)
                yield dict(task=n,control=arm,modified=adjusted,phase=phase,
                    distinct=len(set(cells)),seconds=avg(lambda v,f:price(v)),
                    blocked_s=avg(lambda v,f:v["wait"]),travel_s=avg(lambda v,f:v["travel"]),
                    calls=avg(lambda v,f:v["calls"]),cpu_ms=avg(lambda v,f:v.get("cpu_ms",0.)),
                    P=avg(lambda v,f:v.get("P",0)),used=avg(lambda v,f:v.get("used",0)),
                    G=avg(lambda v,f:v.get("G",0)),flexed_s=avg(lambda v,f:price(f)),
                    saved_s=avg(lambda v,f:price(v)-price(f)),
                    identical=avg(lambda v,f:int(abs(v["elapsed"]-f["elapsed"])<=.00001
                              and v["legs"]==f["legs"] and v["calls"]==f["calls"])),
                    expired=avg(lambda v,f:v.get("expired",0)))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("additional",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--keep",type=Path,help="Add missing controls only, all old positions retained")
    a=p.parse_args()
    base=both(a.additional)
    design_mix=design()
    if not a.read:
        with a.data.open("x",encoding="utf-8") as f:
            for row in run(design_mix,[json.loads(l) for l in a.keep.read_text().splitlines()] if a.keep else ()):
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
    effects=list(compare([json.loads(l) for l in a.data.read_text().splitlines()],base,design_mix))
    save(a.prefix,"REVERSE",[r for r in effects if r["phase"]=="all"])
    save(a.prefix,"REGIMES",effects)
    for r in effects:
        if r["phase"]=="all":
            print(r["task"],r["control"],r["modified"],round(r["saved_s"],4),r["identical"])
