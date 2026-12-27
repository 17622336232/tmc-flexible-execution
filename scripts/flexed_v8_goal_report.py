"""Eligibility, one real timeline and sensitivity to the first-goal probability."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_first_goal import primary,comparable,ARM,root,lines,read,digest,save
from scripts.flexed_v8_goal_trials import ARMS,PHASES,agenda,key,SITES
from scripts.flexed_v8_custody_prior import first_send
from scripts.flexed_v8_entry_pace import clocks


def candidates(rows):
    # Use only completed prior missions. No label from another arm.
    order=sorted({r["group"] for r in rows},key=first_send)
    close={n:max(clocks(root(n)/a)[2] for a in ARM) for n in order}
    for n in order:
        forecast,=[r for r in rows if r["group"]==n and r["arm"]=="flexed"]
        for column in ("selected","nearest"):
            earlier=[r for r in rows if r["arm"]=="flexed" and close[r["group"]]<first_send(n)
                     and r["group"]!=n and r["both_allowed"] and r["accepted_at"]==2
                     and r["goal"]==r["first_arrival"] and r["hit"] is not None]
            exact=[r for r in earlier if forecast["prompt"]==r["prompt"] and
                   forecast["reader"]==r["reader"] and (column=="selected" or
                   r["stationary_nearest"]==forecast["stationary_nearest"])]
            hit=sum(x["hit"] for x in exact)
            yield dict(group=n,kind=column,layouts=len(exact),positive=hit,negative=len(exact)-hit,
                     wide=len(earlier),both_allowed=forecast["both_allowed"],
                     sufficient=bool(len(exact)>=4 and min(hit,len(exact)-hit)>=2))


def timeline(n):
    site=root(n)/"flexed"
    j,_,_=clocks(site)
    f=lines(site/"private/flight/flight.jsonl")
    events=lines(site/"private/robot/scheduler.jsonl")
    t0=read(site/"result.json")["started"]
    stamps=[]
    def append(t,kind,k,number=None):
        stamps.append(dict(group=n,at_s=t-t0,event=kind,site=k,call=number))
    for r in f:
        if r["event"] in ("move_start","move_end","camera_start","camera_end"):
            append(r["t"],r["event"],r["key"])
    for i,r in enumerate(j,1):
        k=r["input"]["geometry"]["station"]
        t=r["dispatched_monotonic_seconds"]
        append(t,"dispatch",k,i)
        append(t+r["connection_phase_seconds"]["submitted"],"written",k,i)
        append(r["return_monotonic_seconds"],"returned",k,i)
    for r in events:
        if r["event"] in ("advance","unused-material","advance-photo"):
            append(r["t"],r["event"],r["site"],r.get("step"))
        if r["event"]=="receipt":
            append(r["t"],"accepted"," ".join(r["accepted"]),r["call"])
    return sorted(stamps,key=lambda q:q["at_s"])


def audit(data):
    if [key(r) for r in data]!=list(agenda()):
        raise ValueError("Incomplete comparison")
    for r in data:
        if r.get("actual_requests")!=0:
            raise ValueError("Only controlled simulation")
        if not r["complete"]:
            continue
        target=r["mask"].index("1")+1
        aligned=r["arm"] not in ("srdrone","typefly")
        order=("S2","S1","S3","S4") if aligned else SITES
        required=order[:order.index("S%d"%target)+1]+("D%d"%target,)
        if ([[k] for k in required]!=r["observed"] or r["legs"][0]!=order[0] or
                not r["reviewed"] or r["calls"]!=1+len(required) or r["legs"][-1]!="H"
                or r["mask"].count("1")!=1 or r["reported"]!=1 or r["missing"] or r["thin"]):
            raise ValueError("Changed order, missing travel clock or unreliable report")
        if r["arm"] in ("W","P","G"):
            if r["phase"]=="no-window":
                if r["pending"] or r["P"] or r["G"]:
                    raise ValueError("Advanced when there was no interval")
            elif not r["pending"] or r["pending"][0]["chosen"]!=r["arm"]:
                raise ValueError("Did not execute registered intervention")


def effects(rows):
    for phase in ("all",*PHASES):
        for arm in ARMS:
            data=[r for r in rows if r["arm"]==arm and phase in ("all",r["phase"])]
            for label in ("all","hit","miss"):
                cells=[v for v in data if label=="all" or (v["mask"][1]=="1")==(label=="hit")]
                ok=[r for r in cells if r["complete"]]
                def average(k):
                    if len(cells)==len(ok) and all(k in v for v in cells):
                        return mean(v[k] for v in cells)
                yield dict(phase=phase,method=arm,goal=label,cells=len(cells),passed=len(ok),
                      elapsed=mean(r["elapsed"] if r["complete"] else 720. for r in cells),
                      **{k:average(k) for k in ("best_first_s","calls","wait","travel","shots","cpu_ms")},
                      P=sum(q.get("P",0) for q in ok),adopted=sum(q.get("used",0) for q in ok),
                      G=sum(q.get("G",0) for q in ok),clipped=sum(q.get("clipped",0) for q in ok))


def crossings(records):
    for phase in ("all",*PHASES):
        table={(r["method"],r["goal"]):r["elapsed"] for r in records if r["phase"]==phase}
        for a,b in (("P","G"),("P","W"),("G","W"),("automatic","same-typefly"),
                    ("P","same-typefly"),("P","typefly"),("automatic","typefly")):
            good=table[b,"hit"]-table[a,"hit"]
            bad=table[b,"miss"]-table[a,"miss"]
            # Differences below 10ms are not a reliable clock treatment.
            cut=-bad/(good-bad) if min(good,bad)<-.01 and max(good,bad)>.01 else None
            yield dict(phase=phase,action=a,against=b,hit_s=good,miss_s=bad,crossing=cut,
                    at_quarter=.25*good+.75*bad,at_half=.5*(good+bad),at_three_quarters=.75*good+.25*bad)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("prefix",type=Path)
    args=parser.parse_args()
    rows=list(comparable(primary()))
    support=list(candidates(rows))
    tape=timeline(84)
    flights=lines(args.archive)
    audit(flights)
    data=list(effects(flights))
    market=list(crossings(data))
    for label,values in (("PRIOR",support),("CLOCK",tape),("SCORES",data),("CHANGE",market)):
        save(args.prefix,label,values)
    print(digest(args.archive),len(flights),sum(r["sufficient"] for r in support))
    for x in market:
        if x["action"]=="P" and x["against"]=="G":
            print(x["phase"],x["hit_s"],x["miss_s"],x["crossing"])
