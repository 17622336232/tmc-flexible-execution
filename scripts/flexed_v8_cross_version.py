"""Recompute whole-mission evidence from the three sealed four-way tables.

Reads no environment secrets, photographs or expected answers. No model,
network, simulator or third-party dependencies are used.
"""
from argparse import ArgumentParser
from csv import DictReader, DictWriter
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

BASE=Path(__file__).resolve().parents[1]/"docs"
ARMS=("original","srdrone","typefly","flexed")
NAMES=("max","passage","stock","named","crack","both","min")
ALIAS={"inventory-threshold":"stock","campus-access-and-fire":"both","crack-and-id":"crack"}
VERSIONS=(("JOINT","joint-01",74,NAMES),("FIELD","field-02",81,NAMES),
          ("MISSION","mission-03",95,("stock","both","crack")))
COST=("restricted_s","wait_s","body_s","other_s","service_s","overlap_s","dispatched",
      "fixed_3_5s","fixed_6s","fixed_9s")
LEGS=("local_legs","local_shutters","local_adopted","strict_early_material",
      "next_legs","next_adopted","deferred")


def table(batch,base=BASE):
    with (base/("FLEXED_V8_"+batch+"_METRICS.csv")).open() as f:
        return list(DictReader(f))


def collect(records,version,first,tasks):
    index={}
    for r in records:
        name=r["method"]
        group=int(r["group"].split("row-cross")[-1])
        key=group,name
        if (key in index or name not in ARMS or r["version"]!=version or r["group"]!="row-cross%d"%group
            or not first<=group<first+len(tasks) or ALIAS.get(r["task"],r["task"])!=tasks[group-first]
            or r["passed"] not in ("True","False") or int(r["cap_s"])!=720):
            raise ValueError("Unmatched version, mission or arm")
        good=r["passed"]=="True"
        d={k:float(r[k]) for k in (*COST,"elapsed_s")}
        legs={k:int(r[k]) for k in LEGS}
        if (not all(isfinite(v) and v>=0 for v in (*d.values(),*legs.values()))
            or not 1<=int(r["dispatched"])<=14 or not 0<=d["restricted_s"]<=720
            or not isclose(d["elapsed_s"] if good else 720,d["restricted_s"],abs_tol=1e-5)
            or abs(d["wait_s"]+d["overlap_s"]-d["service_s"])>1e-5
            or abs(d["body_s"]+d["wait_s"]+d["other_s"]-d["elapsed_s"])>1e-5
            or not legs["strict_early_material"]<=legs["local_adopted"]<=legs["local_shutters"]<=legs["local_legs"]
            or not legs["next_adopted"]<=legs["next_legs"]
            or good and (r["returned"]!="True" or r["delivered"]!=r["required"])):
            raise ValueError("Broken terminal, exposure or service attribution")
        index[key]=dict(**d,**legs,good=good,scene=r["scene"],error=r["errors"],
                        first_width=int(r["first_observed_width"] or 0),omitted=r["controller_width"]=="omitted")
    if set(index)!={(s+first,m) for s in range(len(tasks)) for m in ARMS}:
        raise ValueError("Four outcomes required per position")
    for i,task in enumerate(tasks):
        cells={m:index[first+i,m] for m in ARMS}
        if len({v["scene"] for v in cells.values()})!=1:
            raise ValueError("Different scenes")
        yield first+i,task,cells


def rounded(d):
    return {k:round(v,6) if isinstance(v,float) else v for k,v in d.items()}


def difference(a,b):
    # Always retain the primary capped comparison. There is no action
    # decomposition for the hypothetical part of a failure penalty.
    shared=a["good"] and b["good"]
    d={k:a[k]-b[k] if shared or k=="restricted_s" else None for k in COST}
    fixed=[d[k] for k in COST[-3:]]
    if shared and abs(d["wait_s"]+d["body_s"]+d["other_s"]-d["restricted_s"])>3e-5:
        raise ValueError("Completion gap not conserved")
    return dict(flexed_ok=a["good"],peer_ok=b["good"],both=shared,**d,
                win_real=bool(d["restricted_s"]<0) if shared else None,
                win_all_clocks=bool(max(fixed)<0) if shared else None,
                loss_all_clocks=bool(min(fixed)>0) if shared else None,
                slower_even_free_excess_body=(d["restricted_s"]>max(0.,d["body_s"])) if shared else None)


def derive():
    result={"PAIRS":[],"STAGES":[],"ADVANCES":[]}
    for key,version,first,tasks in VERSIONS:
        group=list(collect(table(key),version,first,tasks))
        for number,t,entries in group:
            a=entries["flexed"]
            result["ADVANCES"].append(dict(version=version,position=number,task=t,scene=a["scene"],
                ok=a["good"],omitted=a["omitted"],**{k:a[k] for k in LEGS}))
            for m in ARMS[:-1]:
                b=entries[m]
                result["PAIRS"].append(rounded(dict(version=version,position=number,task=t,peer=m,
                  flexed_width=a["first_width"],peer_width=b["first_width"],**difference(a,b))))
        for m in ARMS:
            arm=[v[m] for n,t,v in group]
            pairs=[v for v in result["PAIRS"] if v["version"]==version and v["peer"]==m and v["both"]]
            rate={k:sum(r[k] for r in pairs) if pairs else None for k in
                   ("win_real","win_all_clocks","loss_all_clocks","slower_even_free_excess_body")}
            result["STAGES"].append(rounded(dict(version=version,arm=m,positions=len(arm),
                 passed=sum(v["good"] for v in arm),attempts=int(sum(v["dispatched"]for v in arm)),
                 mean_cap=mean(v["restricted_s"]for v in arm),mean_wait=mean(v["wait_s"]for v in arm),
                 shared=len(pairs) if m!="flexed" else None,**rate)))
    return result


def export(directory,verify=False):
    for key,rows in derive().items():
        path=directory/("FLEXED_V8_OFFLINE_"+key+".csv")
        if verify:
            with path.open() as f:
                data=list(DictReader(f))
            if data!=[{k:str(v) if v is not None else "" for k,v in r.items()} for r in rows]:
                raise ValueError("Changed aggregate "+key)
        else:
            with path.open("x",newline="") as f:
                writer=DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(key,len(rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--write",type=Path)
    opt=p.parse_args()
    export(opt.write or BASE,not opt.write)
