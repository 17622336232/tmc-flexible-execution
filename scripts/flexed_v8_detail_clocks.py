"""Matched two-ID sensitivity at the first paid close-up.

Preserve the actual delivery clocks of both arms and report a separate
factorial exercise with whole historical service pairs. Different photos
and service slots mean neither table is a randomized intervention.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean,median

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_sweep_audit import stage


def history(prior):
    groups=defaultdict(list)
    for v in prior["mobile"]:
        if v["role"]=="D" and not v["block"].endswith("/original"):
            groups[v["block"]].append(v)
    split=defaultdict(list)
    lost=0
    for arm,rows in groups.items():
        if any(r["status"]!="complete" for r in rows):
            lost+=1
            continue
        if len(rows)==2 and rows[0]["n"]==3 and rows[1]["n"] in (3,4):
            split[arm.split("/")[0]].append(tuple(r["duration"] for r in rows))
    merged=prior["released_detail_pairs"]
    if not all(r["ok"] for r in merged):
        raise ValueError("Cannot price incomplete calibration as a quick answer")
    return split,merged,lost


def delta(transit,first,last,together):
    if min(transit,first,last,together)<=0:
        raise ValueError("Expected positive service clocks")
    # Both finish at the second D. While the first D request runs, the
    # aircraft can pay for flight and the second capture, never a second
    # simultaneous request. Positive means split questions finish first.
    return together-last-max(0.,first-transit)


def cross(transit,prior):
    groups,pairs,failed=history(prior)
    gains=[]
    for (layout,series),pair in product(groups.items(),pairs):
        gains.append(dict(single=layout,pair=pair["group"],
            delta_s=mean(delta(transit,x,y,pair["duration"]) for x,y in series)))
    values=[k["delta_s"] for k in gains]
    return dict(layouts=len(groups),successful_sequences=sum(map(len,groups.values())),
             incomplete_sequences=failed,pairs=len(pairs),travel_s=transit,
             faster=sum(v>0 for v in values),total=len(gains),mean=mean(values),median=median(values),
             limits=[min(values),max(values)],grid=gains,
             common_clock={str(t):delta(transit,t,t,t) for t in (3.5,6.,9.)})


def observed(ep,cfg):
    metrics,trace=stage(ep,cfg)
    if not metrics["passed"]:
        return None
    g=read(ep/"grade.json")
    clock=[]
    for k,rec in g["evidence"].items():
        if k.startswith("D"):
            clock.append((rec["camera"],k,rec["call"],rec["returned"]))
    clock.sort()
    if len(clock)!=2:
        return None
    choices=lines(ep/"private/robot/scheduler.jsonl")
    jobs,body,_=clock_data(ep)
    ids=[k for _,k,_,_ in clock]
    q=next((e for e in choices if e["event"]=="detail-choice" and e["pending"]==ids),None)
    if not q or not q.get("proof",{}).get("ok"):
        return None
    shots=[v for v in body if v[2]=="photo" and v[3] in ids]
    if len(shots)!=2 or [k for _,_,_,k in shots]!=ids:
        return None
    t1,t2=shots[0][1],shots[1][1]
    flight=[(a,b,what,site) for a,b,what,site in body if a>=t1 and b<=t2]
    if [v[2:] for v in flight]!=[("move",ids[1]),("photo",ids[1])]:
        return None
    begin=read(ep/"result.json")["started"]
    calls=sorted(set(r[2] for r in clock))
    if calls!=list(range(q["step"],len(jobs)+1)):
        return None
    services=[jobs[i-1][1]-jobs[i-1][0] for i in calls]
    # Confirm the non-reset path: the same poses, all earlier S checks
    # settled and no early close-up at the decision boundary.
    if (max(r["returned"] for k,r in g["evidence"].items() if k.startswith("S"))>shots[0][0]
            or len(services)!=(2 if q["selected"]=="single" else 1)):
        return None
    overlap=sum(max(0.,min(b,jobs[i-1][1])-max(a,jobs[i-1][0])) for a,b,_,_ in flight for i in calls)
    return dict(arm=ep.name,route=metrics["route"],details=ids,decision=q,service_s=services,
          wait_s=sum(services)-overlap,covered_s=overlap,motion_photo_s=sum(b-a for a,b,_,_ in flight),
          first_photo_s=t1-begin,second_photo_s=t2-begin,last_answer_s=clock[-1][-1]-begin,
          return_delivery_s=metrics["elapsed_s"]+begin-clock[-1][-1],elapsed_s=metrics["elapsed_s"],
          seal=trace.get("seals",digest(ep/"digests.json")))


def run(group):
    folder=BASE/group
    manifest=read(folder/"registration.json")
    cfg=manifest["config"]
    p=Path(cfg["history"])
    if manifest["files"][str(p)]!=digest(p):
        raise ValueError("Unfrozen history")
    a,b=(observed(folder/k,cfg) for k in ("flexed","without-history"))
    if not (a and b and a["route"]==b["route"] and len(a["service_s"])==2 and len(b["service_s"])==1):
        return dict(available=False,group=group,why="No opposing two-ID choices on a common route")
    estimate=a["decision"]["value"]["body_s"]
    phases={k:b[k]-a[k] for k in ("first_photo_s","second_photo_s","wait_s","last_answer_s",
                                   "return_delivery_s","elapsed_s","motion_photo_s")}
    if abs(phases["last_answer_s"]+phases["return_delivery_s"]-phases["elapsed_s"])>1e-6:
        raise ValueError("Inconsistent full completion measurement")
    return dict(group=group,available=True,code=digest(Path(__file__)),prior=digest(p),
           scope="Conditional same-position exposure clocks. No repeated service assumed. No independence.",
           split=a,combined=b,delta=phases,grid=cross(estimate,read(p)),
           replay={r["arm"]:delta(r["motion_photo_s"],*a["service_s"],*b["service_s"]) for r in (a,b)})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    value=run(args.group)
    write(args.out,value)
    print(value.get("delta",value.get("why")),value.get("replay"))
    print({k:v for k,v in value.get("grid",{}).items() if k!="grid"})
