"""Controlled first-cut interventions, never an online history.

Expose each *legal schedule* to the same clocks as both preserved program
adapters. The fictional trigger-independent calibration below only induces
the requested intervention, like setting the early-collection arm. No credit
for autonomous discovery or success on an actual image.
"""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from statistics import mean

from research.flexed_v8.history import digest
from research.flexed_v8.split_survey import signature
from scripts.flexed_v8_conditioned_programs import targets,observations,checked
from scripts.flexed_v8_choice_gate import instrument
from scripts.flexed_v8_width_control import (
    entry,prior,study,controls,read,BANK,PHASES,Calendar,replay,GROUPS,BASE,save_table)
from scripts.flexed_v8_width_support import calibrated
from scripts.flexed_v8_preference_control import observed

REF=BASE/"component-clocks-01/progs02.jsonl"
HASH="c1dd027b0fa59c698a4e110020611569aaec76bc7f5750aff67043d5641b7e87"
ARMS=("srdrone","typefly","frozen","split-1","split-2","split-3")


def references():
    if digest(REF)!=HASH:
        raise ValueError("Reference arm changed")
    mix,universe=targets(list(observations()))
    original=checked([json.loads(v) for v in REF.read_text().splitlines()],universe)
    if not all(q["connector_clocks"] and not q["missing"] and not q["thin"] for q in original.values()):
        raise ValueError("Different physical clock version")
    return mix,universe,original


def intervention(sensor,cut):
    """Synthetic pressure unrelated to model answers, world or actual service tape."""
    field,release,order,stamp=signature(sensor,("S1","S2","S3","S4"))
    def row(*ts):
        stimulus=[False,True,False,True] if field!="box_count" else [1,3,1,2]
        return dict(status="complete",duration=ts,write_s=[1.]*len(ts),values=stimulus)
    return [dict(block="controlled-%d"%i,field=field,release=release,order=order,instrument=stamp,
                 cut=cut,bound=True,agree=True,each=row(7.,7.,7.,7.),joint=row(12.),
                 split=row(5.,4.),synthetic=True) for i in range(4)]


def trial(n,mask,phase,cut,h,clocks,offer):
    cfg=study(n)
    sensor=controls(cfg)["inspection"]
    if getattr(sensor,"single_target",False):
        raise ValueError("Do not group an early-stop task")
    cal=Calendar(clocks,cfg["transfer"]["scene"])
    log={}
    def watch(events,cam):
        if cam.env.epoch!="controlled":
            raise ValueError("No simulated calibration in real flights")
        verified=observed(events,cam)
        q,=[e for e in events if e.get("stage")=="grouping"]
        cut_taken=q.get("changed") and q.get("selected")=="split"
        if cut_taken and (cam.widths[:2]!=[cut,4-cut] or not q["proof"]["ok"]):
            raise ValueError("A cut was not delivered")
        if cut_taken and [k for k,_ in cam.asked[:4]]!=["S1","S2","S3","S4"]:
            raise ValueError("Different obligations or order")
        advances=[e for e in events if e["event"]=="advance" and e["step"]==2]
        if cut_taken and (len(advances)>1 or any(a["site"]!="S%d"%(cut+1)
             or not a["local_write"]<=a["t"]<cam.ends[2] for a in advances)):
            raise ValueError("Wrong issue time at survey cut")
        log.update(taken=bool(cut_taken),why=q["why"],early_first=bool(advances),
                   schedule=cam.widths,questions=verified["ordered_questions"],
                   primary_covered=verified["adopted"],delivered_P=verified["timely"])
    history=dict(h,split_history=intervention(sensor,cut))
    outcome=replay(n,tuple(v=="1" for v in mask),phase,"frozen-flexed",offer,history,cal,watch=watch,
                    clock_class=instrument(cfg),experiment=dict(split_survey=True))
    return dict(group=n,mask=mask,phase=phase,arm="split-%d"%cut,thin=cal.stats["sparse"],
                missing=cal.stats["fallbacks"],**log,**outcome)


def experiments(universe):
    platform=calibrated()
    old=read(BANK)
    for n in GROUPS:
        if getattr(controls(study(n))["inspection"],"single_target",False):
            continue
        offer=entry(n,"flexed",protocol=study)
        h=prior(n-7,old)
        for mask,p,cut in product(universe[n],PHASES,(1,2,3)):
            yield trial(n,mask,p,cut,h,platform,offer)
        print("controlled",n,flush=True)


def collect(raw,universe,old):
    extra={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in raw}
    want=set()
    book=dict(old)
    for n in GROUPS:
        omitted=getattr(controls(study(n))["inspection"],"single_target",False)
        for m,p,a in product(universe[n],PHASES,ARMS[3:]):
            cell=n,m,p,a
            if omitted:
                # A named search is not required to finish the primary survey.
                book[cell]=dict(old[n,m,p,"frozen"],taken=False)
            else:
                want.add(cell)
    if set(extra)!=want or len(extra)!=len(raw) or any(not r["complete"] or r["calls"]>14 or
            r["travel"]>240. or r["elapsed"]>720. or r["thin"] or r["missing"] for r in raw):
        raise ValueError("Incomplete or unsupported intervention table")
    return {**book,**extra}


def report(book,mixes):
    def time(v):
        return v["elapsed"]+.001*v.get("cpu_ms",0.)
    for tag,hist in mixes.items():
        for n in (*GROUPS,"all"):
            focus=GROUPS if n=="all" else (n,)
            for arm in ARMS:
                def stat(f):
                    return round(mean(mean(f(book[k,m,p,arm],book[k,m,p,"frozen"],
                                        book[k,m,p,"srdrone"],book[k,m,p,"typefly"])
                              for m,p in product(hist[k],PHASES)) for k in focus),6)
                yield dict(source=tag,task=n,arm=arm,seconds=stat(lambda a,*_:time(a)),
                       calls=stat(lambda a,*_:a["calls"]),motion=stat(lambda a,*_:a["travel"]),
                       wait=stat(lambda a,*_:a["wait"]),cpu_ms=stat(lambda a,*_:a.get("cpu_ms",0.)),
                       taken=stat(lambda a,*_:a.get("taken",False)),
                       gain_previous=stat(lambda a,v,*_:time(v)-time(a)),
                       gain_tree=stat(lambda a,v,s,t:time(s)-time(a)),
                       gain_script=stat(lambda a,v,s,t:time(t)-time(a)),
                       gain_best_stream=stat(lambda a,v,s,t:t["ideal_prefix_s"]-time(a)),
                       beats_both=stat(lambda a,v,s,t:time(a)<min(time(s),time(t))-.0001))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("table",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    weights,universe,book=references()
    if not args.read:
        with args.data.open("x",encoding="utf-8") as handle:
            for cell in experiments(universe):
                print(json.dumps(cell,allow_nan=False),file=handle,flush=True)
    rows=[json.loads(v) for v in args.data.read_text().splitlines()]
    result=list(report(collect(rows,universe,book),weights))
    save_table(args.table,result)
    print("trials / actual splits / overruns",len(rows),sum(r["taken"] for r in rows),sum(r["expired"] for r in rows))
    for v in result:
        if v["task"]=="all":
            print(v["source"],v["arm"],v["seconds"],v["gain_tree"],v["gain_script"])
