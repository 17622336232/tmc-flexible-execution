"""No camera or model calls. Exercise the deployed receiver on identical answer tapes.

Next-stop costs use frozen historical trajectories before all four layouts.
The body clock, receipt times and answer patterns are controlled perturbations.
No manager gets the tape. The validation below runs only after termination.
"""
from argparse import ArgumentParser
from csv import DictWriter
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_implicit_follow import PHASES,run,masks,prior,read
from scripts.flexed_v8_material_protocol import FORECAST_GROUPS


def inspect(events):
    issued=[]
    entries=[r for r in events if r.get("stage")=="released-order"]
    ends={v["step"]:v for v in events if v["event"]=="pair-follow"}
    offered=[r for r in events if r["event"]=="authorized-prefix"]
    if entries and (len(offered)!=1 or offered[0]["supplied_secondary"]):
        raise ValueError("Overridden controller order")
    for r in entries:
        following=ends.get(r["step"])
        if not following or set(r["ready"])!=set(following["remaining"]):
            raise ValueError("Outstanding ledger or issued action changed")
        done={k for i,x in ends.items() if i<=r["step"] for k in x["served"]}
        if not {"S1","S2","S3","S4"}<=done:
            raise ValueError("Premature reordering")
        if r["selected"]!="reorder":
            if r.get("order",[])!=r.get("before",[]):
                raise ValueError("Rejected change altered the schedule")
            continue
        if (sorted(r["order"])!=sorted(r["ready"]) or sorted(r["before"])!=sorted(r["ready"])
                or r["order"]==r["before"] or r["gain_s"]<=r["margin"] or r["risk_delta"]!=0.
                or not r["proof"]["ok"] or not r["reference"]["ok"] or r["compute_s"]>=.04
                or r["order"][0]!=following["next"] or following["early"]):
            raise ValueError("Uncertified change of order")
        issued.append(r)
    return dict(checked=len(entries),switches=len(issued),
                gain=round(sum(e["gain_s"] for e in issued),6),
                route=" ".join(r["next"] for r in ends.values()))


def cells():
    for n in FORECAST_GROUPS:
        h=prior(n)
        for bits,(t,u) in product(masks(n),PHASES):
            for tag in ("prior","released"):
                events=[]
                v=run(n,bits,t,"full",h,extras=dict(schedule_released=tag=="released"),
                      upload=u,omit_order=True,examine=events.extend)
                yield dict(v,version=tag,setup=u,**inspect(events))


def paired(rows):
    by={(v["scope"],v["case"],v["seconds"],v["setup"],v["version"]):v for v in rows}
    if len(by)!=len(rows) or len(by)!=sum(1 for n in FORECAST_GROUPS for _ in masks(n))*2*len(PHASES):
        raise ValueError("Unexpected or repeated conditions")
    for n in FORECAST_GROUPS:
        for bits,(t,u) in product(masks(n),PHASES):
            key=(n,"".join(str(int(b)) for b in bits),t,u)
            old,new=[by[key+(k,)] for k in ("prior","released")]
            if old["checked"] or (n==65 and (old["P"] or new["P"])):
                raise ValueError("Unauthorized operation")
            if t==u and any(r["P"] or r["G"] for r in (old,new)):
                raise ValueError("Moved without confirmed waiting")
            if old["calls"]!=new["calls"]:
                raise ValueError("Different released questions")
            gap=round(old["elapsed"]-new["elapsed"],6)
            yield dict(group=n,pattern=key[1],service_s=t,upload_s=u,old_s=old["elapsed"],new_s=new["elapsed"],
                       old_wait=old["wait"],new_wait=new["wait"],calls=new["calls"],
                       old_flight=old["travel"],new_flight=new["travel"],
                       old_shots=old["shots"],new_shots=new["shots"],
                       old_cpu_ms=old["cpu_ms"],new_cpu_ms=new["cpu_ms"],old_route=old["route"],new_route=new["route"],
                       reviews=new["checked"],changed=new["switches"],quoted_s=new["gain"],
                       saved_s=gap,including_cpu_s=round(gap+(old["cpu_ms"]-new["cpu_ms"])/1000,6),
                       expired=old["expired"]+new["expired"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--table",type=Path)
    p.add_argument("--read",action="store_true")
    a=p.parse_args()
    data=read(a.file) if a.read else list(cells())
    if not a.read:
        write(a.file,data)
    pairs=list(paired(data))
    for n in (None,*FORECAST_GROUPS):
        part=[r for r in pairs if n is None or r["group"]==n]
        print(n,len(part),{k:round(mean(r[k] for r in part),5) for k in
                          ("old_s","new_s","old_wait","new_wait","saved_s","including_cpu_s","new_cpu_ms")},
              {k:sum(r[k] for r in part) for k in ("reviews","changed","expired")},
              "faster",sum(r["saved_s"]>0 for r in part),"slower",sum(r["saved_s"]<0 for r in part))
    if a.table:
        with a.table.open("x",newline="") as f:
            w=DictWriter(f,fieldnames=list(pairs[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(pairs)
