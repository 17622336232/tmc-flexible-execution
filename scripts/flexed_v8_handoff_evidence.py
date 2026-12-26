"""Check controls against the actual scope and historical opportunities.

No sensor answer, motion schedule, or evidence is injected into a new
online episode. Keep failed entries in the historical denominator.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from scripts.flexed_v8_field_protocol import BASE,SOURCES,GROUPS
from scripts.flexed_v8_width_distribution import PREVIOUS
from scripts.flexed_v8_handoff_clocks import augmented,records
from scripts.flexed_v8_residual_control import trial,inputs,positions,save,opposite
from scripts.flexed_v8_visible_execution import cpu_stress


def historical():
    for n in PREVIOUS+SOURCES+GROUPS:
        d=BASE/("row-cross%02d"%n)/"flexed"
        sha=read(d/"digests.json")
        def check(name):
            if digest(d/name)!=sha[name]:
                raise ValueError("Changed historical attempt")
            return d/name
        grade=read(check("grade.json"))
        name="private/robot/scheduler.jsonl"
        if name in sha:
            jobs=lines(check(name))
        elif ((d/name).exists() or "failed-request" not in grade.get("failures",[])
                or grade["strict"]):
            raise ValueError("A missing scheduler is not evidence of no opportunity")
        else:
            jobs=[]
        bound=[e for e in jobs if e["event"]=="relation-response"]
        accepted=[e for e in bound if e["status"]=="confirmed"]
        late=[e for e in accepted if e["visible"]]
        yield dict(layout=n,strict=grade["strict"],log=name in sha,interface=bool(bound),
                replies=len(bound),accepted=len(accepted),already_measured=len(late))


def verify_clocks(before,after):
    old={(r["pair"],r["active"]):r for r in lines(before)}
    new={(r["pair"],r["active"]):r for r in lines(after)}
    if len(old)!=720 or set(old)!=set(new):
        raise ValueError("Incomplete interventions")
    for k,b in new.items():
        a=old[k]
        if any(a[f]!=b[f] for f in ("kind","preference","phase","start","primary","secondary",
                                    "matched","omitted","n_fields","complete")):
            raise ValueError("Changed intervention")
        if b["missing"] or b["thin"]:
            raise ValueError("Unmeasured route")
    return sum(a["legs"]!=new[k]["legs"] or a["order"]!=new[k]["order"] for k,a in old.items())


def retained(closures):
    params=inputs()[:2]+(augmented(),)
    for j,(front,side,kind,view,mode,phase) in enumerate(positions()):
        if mode!="together" or kind!="design":
            continue
        r=trial(*params,view,mode,phase,front,side,True,force=False)
        incumbent=closures[j]
        if (r["width"]!=4 or r["omitted"] or not r["complete"] or opposite(view) not in r["order"]
                or r["n_fields"]!=incumbent["n_fields"] or r["calls"]!=incumbent["calls"]):
            raise ValueError("A changed, unpriced camera request escaped")
        yield dict(pair=j,**r)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--guarded",type=Path)
    args=p.parse_args()
    root=args.directory
    reports=list(historical())
    print(len(reports),"events",sum(v["replies"] for v in reports),"confirmed",
            sum(v["accepted"] for v in reports),"with observations",
            sum(v["already_measured"] for v in reports))
    print("changed in stricter receiver",verify_clocks(root/"obligations02.jsonl",root/"obligations03.jsonl"))
    save(root/"final","HISTORY",reports)
    save(root/"final","MOTION",records())
    save(root/"final","WINDOW",cpu_stress())
    if args.guarded:
        before={x["pair"]:x for x in lines(root/"obligations03.jsonl") if not x["active"]}
        with args.guarded.open("x") as f:
            for r in retained(before):
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
        print("Kept original grouped service",len(lines(args.guarded)))
