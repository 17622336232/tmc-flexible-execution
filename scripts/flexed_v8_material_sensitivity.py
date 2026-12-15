"""Exploratory, controlled V8 check. Change only the policy's past experience.

Historical costs and labels are private. Every perturbation is applied to
a temporary deep copy. Only one of the twelve settings is unperturbed.
No service or camera request is sent. A simulator holds the same unseen
sixteen return masks and service clock for each historical setting.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_material_protocol import RELEASE_GROUPS,trial,controls
from scripts.flexed_v8_release_control import masks,prior,run,read,write

SETTINGS=("none","observed","all")
MULTIPLIERS=(.25,.5,1.,2.)


def stress(history,spec,mult,phase,timeout=45.):
    """Negative/positive extremes bound the possible release frequency.
    Never alter a real failure or the live receiver's answers.
    """
    if phase not in SETTINGS or mult not in MULTIPLIERS or not getattr(spec,"precollect",False):
        raise ValueError("Not a registered stress test")
    h=dict(history,two_views=deepcopy(history["two_views"]))
    if phase=="observed" and mult==1.:
        return h
    for r in h["two_views"]:
        if r["field"]!=spec.first or r["n"]!=1 or r["status"]!="complete":
            continue
        a=r.get("write_s") or 0.
        t=a+(r["duration"]-a)*mult
        if t>=timeout:
            r.update(duration=timeout,outcome=[],status="timeout")
            continue
        r["duration"]=t
        if phase!="observed":
            v=phase=="all"
            candidates=([True,False] if type(r["outcome"][0]) is bool else
                        sorted({u["outcome"][0] for u in history["two_views"]
                                if u["field"]==spec.first and u["n"]==1 and u["status"]=="complete"}))
            result=next(x for x in candidates if spec.valid(spec.first,x) and spec.matches(x)==v)
            r["outcome"]=[result]
    return h


def scopes():
    return [n for n in RELEASE_GROUPS if getattr(controls(trial(n))["inspection"],"precollect",False)]


def cells():
    for n in scopes():
        old=prior(n)
        spec=controls(trial(n))["inspection"]
        for mult,phase in product(MULTIPLIERS,SETTINGS):
            h=stress(old,spec,mult,phase)
            for bits in masks(n):
                events=[]
                v=run(n,bits,4.5,"full",h,upload=1.,omit_order=True,examine=events.extend)
                q=next(e for e in events if e.get("stage")=="pending")
                applicable={k[0] for k in q["alternatives"] if q["checks"][k]["ok"]}
                if q["incumbent"]["visible"] or q["at"]!="S1" or q["step"]!=2 or applicable!={"G","P"}:
                    raise ValueError("Incomparable information or permissions")
                starts=[e for e in events if e["event"]=="advance" and e["step"]==q["step"]]
                selected=starts[0]["selected"] if starts else "W"
                if selected!=q["selected"]:
                    raise ValueError("A quote was not actually executed")
                yield dict(v,history=phase,factor=mult,first=selected,support=q.get("blocks",0),
                           reason=q["why"],default=phase=="observed" and mult==1.)


def summary(rows):
    if len(rows)!=len(scopes())*len(MULTIPLIERS)*len(SETTINGS)*16:
        raise ValueError("Incomplete grid")
    for n,t,phase in product(scopes(),MULTIPLIERS,SETTINGS):
        a=[r for r in rows if (r["scope"],r["factor"],r["history"])==(n,t,phase)]
        if len(a)!=16 or {r["case"] for r in a}!={format(i,"04b") for i in range(16)}:
            raise ValueError("Missing or duplicated ground events")
        decisions={r["first"] for r in a}
        if len(decisions)!=1 and not any(r["expired"] for r in a):
            raise ValueError("Future simulator labels influenced the same initial decision")
        yield dict(group=n,assumption=phase,historical_factor=t,
                   unmodified=a[0]["default"],first=" ".join(sorted(decisions)),
                   masks=len(a),blocks=a[0]["support"],expired=sum(r["expired"] for r in a),
                   **{k:round(mean(r[k] for r in a),6) for k in
                      ("elapsed","wait","travel","calls","shots","cpu_ms")},
                   **{k:sum(r[k] for r in a) for k in ("P","G","W")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--read",action="store_true")
    opt=p.parse_args()
    data=read(opt.raw) if opt.read else list(cells())
    if not opt.read:
        write(opt.raw,data)
    rows=list(summary(data))
    for n in scopes():
        print(n,[r["first"] for r in rows if r["group"]==n])
    print(len(data),"controlled completions",sum(r["expired"] for r in rows),"time limits")
    if opt.table:
        save_table(opt.table,rows)
