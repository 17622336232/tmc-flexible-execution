"""Bound variable-sized front requests with independent event and clock checks."""
from argparse import ArgumentParser
from itertools import product,combinations_with_replacement
from pathlib import Path
from statistics import median
from time import perf_counter

from research.flexed_v8 import frontier_batches as widths
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import State
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit
from scripts.flexed_v8_sweep_clocks import brute

DEVELOPMENT=Path("config/flexed_v8_mobile_14.json")


def independent(n,opt,backwards=False):
    order=tuple("S%d"%(i+1) for i in range(n))
    if backwards:
        order=order[::-1]
    s=State(order,{},order[0],0.,710.,13,3,235.)
    before=perf_counter()
    proposed=widths.catalogue(s,opt)
    planning=(perf_counter()-before)*1e3
    tables=[]
    # All binary label histories and every subset/multiset of up to
    # three omitted fields. No state uses a label before the reply.
    for row in proposed:
        w=tuple(map(len,row["packets"]))
        actual=[0.,0.,0]
        out=total=0
        for bits in product((False,True),repeat=n):
            pos=[k for k,v in zip(order,bits) if v]
            fields=order+tuple("D"+k[1:] for k in pos)
            for k in range(4):
                for missing in combinations_with_replacement(fields,k):
                    clocks=brute(order,pos,missing,opt,widths=w)
                    total+=1
                    if any(x>row[key]+1e-5 for x,key in zip(clocks,("seconds","motion","sends"))):
                        out+=1
                    actual=list(map(max,actual,clocks))
        paid=[row[k] for k in ("seconds","motion","sends")]
        full=all(x<y for x,y in zip(actual[:2],(s.remaining,s.motion_left))) and actual[2]<=s.sends
        tables.append(dict(widths=w,can_execute=row["ok"],reason=row["why"],booked=paid,
            max_charged=actual,cases=total,uncovered=out,decision_mismatch=row["ok"]!=full))
    return dict(size=n,reverse=backwards,choices=len(tables),planning_ms=planning,rows=tables,
                total=sum(v["cases"] for v in tables),uncovered=sum(v["uncovered"] for v in tables),
                decision_mismatches=sum(v["decision_mismatch"] for v in tables))


def sealed_start(ep,opt,history,clocks):
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    robot=ep/"private/robot"
    audit(ep,cfg)
    calls=lines(robot/"model_calls.jsonl")
    journal=lines(robot/"scheduler.jsonl")
    offered=next((e for e in journal if e["event"]=="work-update" and e["call"]==1),{})
    j,b,_=clock_data(ep)
    order=tuple(offered.get("scope",()))
    if not order or not offered.get("on_owed"):
        return dict(group=ep.parent.name,support=False,reason="no-authority")
    first=next((r for r in b if r[3]==order[0] and r[2]=="photo"),None)
    if not first or first[1]>j[1][0]:
        return dict(group=ep.parent.name,support=False,reason="no-first-image")
    taken=sum(z-a for a,z,k,v in b if k=="move" and z<first[1])
    deadline=lines(ep/"private/flight/flight.jsonl")[0]["until"]
    s=State(order,{},order[0],0.,deadline-first[1],cfg["per_arm"]-1,3,cfg["motion_budget"]-taken)
    catalogue=widths.catalogue(s,opt)
    allowed=[tuple(map(len,v["packets"])) for v in catalogue if v["ok"]]
    result=dict(group=ep.parent.name,arm=ep.name,seal=digest(ep/"digests.json"),
                remaining=s.remaining,motion=s.motion_left,admissible=allowed,support=True)
    if len(j)<3 or calls[1]["input"]["geometry"]["station"]!=order[0]:
        return dict(result,clock_support=False,reason="no-ordinary-start")
    result["first_call_s"]=j[1][1]-j[1][0]
    head=[v for v in b if v[0]>=j[1][0] and v[1]<j[2][0]]
    if [v[2:] for v in head[:2]]==[("move",order[1]),("photo",order[1])]:
        t0,t1=j[1][:2]
        result["head_extra_overlap_ceiling_s"]=min(t1-t0,sum(end-start for start,end,*_ in head[:2]))-sum(
            max(0.,min(t1,end)-max(start,t0)) for start,end,*_ in head[:2])
    if len(j)<7 or [q["input"]["geometry"]["station"] for q in calls[1:7]]!=list(order):
        return dict(result,clock_support=False,reason="different-prefix")
    before=[a for a in b if a[2]=="photo" and a[1]<=j[6][0] and a[0]>=first[0]]
    hops=[a for a in b if a[2]=="move" and a[1]<=j[6][0] and a[0]>=first[0]]
    if [t[3] for t in before]!=list(order) or [t[3] for t in hops]!=list(order[1:]):
        return dict(result,clock_support=False,reason="different-flight")
    if any(v.get("error") for v in calls[1:7]):
        return dict(result,clock_support=False,reason="failed-surface-request")
    if any(q["input"].get("pending_surveys") for q in calls[1:7]):
        return dict(result,clock_support=False,reason="different-attachments")
    shots=[v[1]-v[0] for v in before]
    advances=[r[1]-r[0]+v for r,v in zip(hops,shots[1:])]
    singles=[t[1]-t[0] for t in j[1:7]]
    ordinary=sum(max(t,f) for t,f in zip(singles,advances))+singles[-1]
    paired=[v["duration"] for v in history["adjacent_surveys"] if v["ok"]]
    data=[]
    for sizes in allowed:
        for variable in clocks:
            at=0
            prices=[]
            for n in sizes:
                prices.append(singles[at] if n==1 else max(paired) if n==2 else variable)
                at+=n
            v=widths.forecast(sizes,advances,shots,lambda i,n:prices[i])
            cost=v["seconds"]+opt["compute_ms"]/1000.*(len(order)+len(sizes))
            data.append(dict(shape=sizes,test_three_s=variable,first_s=cost,
                             saving_vs_full_async_s=ordinary-cost))
    return dict(result,clock_support=True,normal_occupancy_s=ordinary,observations=shots,
                shifts=advances,single_service_s=singles,pair_pressure=max(paired),scenarios=data)


def measure(opt):
    history=read(BASE/"row-history-14-transfer.json")
    clocks=(4.,6.,8.,10.,15.)
    # Same scope for all observations. No current reply is used to select a plan.
    return [sealed_start(BASE/("row-dev%02d"%i)/"flexed",opt,history,clocks) for i in range(4,15)]+[
            sealed_start(BASE/"row-pressure01"/"without-history",opt,history,clocks)]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("oracle","cost"))
    p.add_argument("--out",type=Path,required=True)
    arg=p.parse_args()
    if arg.out.exists():
        p.error("Existing record")
    opt=dict(read(DEVELOPMENT)["policy"],flexible_width=True)
    rows=[]
    if arg.mode=="oracle":
        for n in range(3,7):
            for rev in (False,True):
                result=independent(n,opt,rev)
                rows.append(result)
                print(n,rev,result["choices"],result["total"],result["uncovered"],
                      result["decision_mismatches"],round(result["planning_ms"],3),flush=True)
    else:
        rows=measure(opt)
        for r in rows:
            print(r["group"],r.get("reason","supported"),round(r.get("head_extra_overlap_ceiling_s",-1),2),
                  len(r.get("admissible",[])))
    write(arg.out,dict(rows=rows,sources={str(f):digest(f) for f in (DEVELOPMENT,Path(__file__),
          Path(widths.__file__),Path("scripts/flexed_v8_sweep_clocks.py"),BASE/"row-history-14-transfer.json")},
          scope="Resource oracle or fixed-route time sensitivity. No new mission, no new judgment, no transfer of grades."))
