"""Pressure-test quote ordering on the registered seven proposal shapes.

Capture only inputs to the first level of the controller decision. Score
identical copies on an unclipped virtual processor. A synthetic delay in
the optional second-leg projection tests expiry only. No sensor is run
between compared quotes and no cost measured here enters the controller.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import thread_time
from statistics import median
from unittest.mock import patch
from copy import copy

from research.flexed_v8 import conditional_choice as choice,material_execution as engine,proof
from scripts.flexed_v8_field_control import one,read,prior,BANK,archive,masks
from scripts.flexed_v8_field_protocol import GROUPS,SOURCES
from scripts.flexed_v8_cohort_report import save_table


def clone(a):
    # The history and calibration are immutable here. Per-event caches
    # and local updates must be separate on both sides of the contrast.
    costs=copy(a[5])
    for name,rows in vars(costs).items():
        if type(rows) in (dict,list,set):
            setattr(costs,name,rows.copy())
    return (a[0],dict(a[1]),*a[2:5],costs,dict(a[6]),*a[7:])


def paired(args,kw,staged,delay):
    args=clone(args)
    now=[0.]
    branch=[]
    raw=choice.select
    opts=dict(args[6],staged_quotes=staged)
    limit=opts["compute_ms"]*.001
    def extra(*a,**k):
        # Trigger only when evaluating a second leg within this quote.
        # Never simulate the arrival of an observation here.
        if not k.get("stored"):
            raise ValueError("Unexpected recursion")
        branch.append(True)
        now[0]+=delay*limit
        return raw(*a,**k)
    with patch.object(choice,"select",extra),patch.object(choice,"perf_counter",lambda:now[0]),\
         patch.object(proof,"perf_counter",lambda:now[0]):
        t=thread_time()
        quote=raw(*args[:6],opts,*args[7:],**dict(kw,until=limit))
        ms=1000*(thread_time()-t)
    if quote["selected"]!="W":
        s=quote["scores"][quote["selected"]]
        if (not s.get("accepted") or s["gain_s"]<=opts["margin"] or s["risk_delta"]>0
                or not quote["proof"]["ok"] or quote["compute_s"]>=limit):
            raise ValueError("Inadmissible partial quote")
    return quote,len(branch),round(ms,6)


def compare(args,kw,reverse):
    order=(True,False) if reverse else (False,True)
    full={s:paired(args,kw,s,0.) for s in order}
    a,b=(full[s][0] for s in (False,True))
    fields=("selected","target","why","delayed","proof","visits","return_order","alternatives","checks","scores")
    if any(a.get(k)!=b.get(k) for k in fields):
        raise ValueError("Changed full-information quotes")
    record=dict(selected=a["selected"],phase1_ms=full[False][2],phase2_ms=full[True][2],
                old_projections=full[False][1],new_projections=full[True][1],
                soft_before="",soft_after="",hard_after="")
    if full[False][1] and full[True][1]:
        for s,key in ((False,"soft_before"),(True,"soft_after")):
            x,_,_=paired(args,kw,s,.975)
            record[key]=x["selected"]
            if x["selected"]!="W" and x["scores"][x["selected"]]!=a["scores"][x["selected"]]:
                raise ValueError("Credit from an incomplete score")
        x,_,_=paired(args,kw,True,1.025)
        record["hard_after"]=x["selected"]
        if x["selected"]!="W" or x["why"]!="calculation-limit":
            raise ValueError("Executed after the hard deadline")
    return record


def run():
    history=read(BANK)
    clocks=list(archive())
    step=0
    for n,source in zip(GROUPS,SOURCES):
        h=prior(source,history)
        for idx,mask in enumerate(masks(source),1):
            snapshots=[]
            # Do not charge instrumentation against the live event. Keep
            # each frozen input detached from the following state updates.
            def capture(*a,**k):
                info={key:v for key,v in k.items() if key!="until"}
                snapshots.append((clone(a),info))
                return engine_select(*a,**k)
            engine_select=engine.select
            with patch.object(engine,"select",capture):
                out=one(n,mask,False,"ordinary",clocks,h)
            for j,(a,k) in enumerate(snapshots,1):
                step+=1
                yield dict(group=n,case=idx,event=j,trace_expirations=out["expired"],**compare(a,k,step%2==0))


def report(rows):
    print("positions",len(rows),"original",Counter(r["selected"] for r in rows),
          "first-stage CPU median ms",*(round(median(float(r[k]) for r in rows),4)
                                         for k in ("phase1_ms","phase2_ms")))
    print("projections",*(sum(int(r[k]) for r in rows) for k in ("old_projections","new_projections")))
    print("stressed",Counter((r["soft_before"],r["soft_after"]) for r in rows if r["hard_after"]))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--table",type=Path)
    opt=p.parse_args()
    data=list(run())
    if opt.table:
        save_table(opt.table,data)
    report(data)
