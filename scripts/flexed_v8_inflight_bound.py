"""A bounded event actuator: direct single legs and causal request occupancy."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from math import dist,ceil
from pathlib import Path
from time import perf_counter

from research.flexed_v8.pending_slot import PendingSlot,EventBounds
from scripts.flexed_v8_joint_load import (cc,at_write,alternatives,instructions,legal_outcomes,Budget,
                      thresholds,verify,evaluated,GROUPS,DIMS,lines,digest,save,ARCHIVE)

SEAL="bcd9d720eccea31201e8c1a3134aa0080f695eecfc3048719c70b47d6c48ce99"


def event_paths(path,visits,g,o,repair):
    """An alternative explicit event expansion.

    Each issued move is atomic here. A map refusal leaves the previous
    checkpoint. The successful branch can expire a retained photo. Keep
    fields, photography, requests and home separate. The last launch
    reserves even a subsequent shutter, whether it will occur or not.
    """
    start=path[0][-1]
    m,r,s,h,c=(o[k+"_bound"] for k in ("move","photo","service","home","check"))
    def distance(a,b):
        return dist([g[a][k] for k in "xyz"],[g[b][k] for k in "xyz"])
    def via(a,b):
        return 0 if a==b else 1+sum(k[0]=="S" and k not in {a,b} and
                   distance(k,b)+.5<=distance(a,b)+.21 for k in g)
    for j in range(1+len(visits)):
        pose=visits[j-1] if j else start
        ends=path[1:]
        saved=visits[:max(0,j-1)]
        choices=["restore","empty"]
        if ends and len(ends[0])==1 and ends[0][0] in saved:
            choices.append("kept")
        for branch in choices:
            shots=legs=j
            messages=1
            if branch=="restore":
                legs+=via(pose,start)
            else:
                previous=pose
                for k,group in enumerate(ends):
                    for target in group:
                        if k==0 and branch=="kept":
                            continue
                        legs+=via(previous,target)
                        shots+=1
                        previous=target
                    messages+=1
            for _ in range(1+int(repair)):
                shots+=1
                messages+=1
            after=(legs-j)*m+(shots-j)*r+(messages-1)*s+h+c*(2+legs+shots+messages*2)
            # Use the closure of a strictly-before deadline. With two
            # launches only the first is already inside the service.
            serial=Budget(s+j*(m+r)+after,legs*m+h,messages)
            concurrent=Budget(max(s,(m+r)*max(j-1,0))+min(j,1)*(m+r)+after,legs*m+h,messages)
            yield j,branch,serial,concurrent


def timeline(opts):
    """First completion, camera close, dispatch and receipt boundaries."""
    m,r,s=(opts[k+"_bound"] for k in ("move","photo","service"))
    first=.04
    close=first+m+r
    again=close+.04
    critical=(first,first+m,close,again,again+m,again+m+r,s)
    observed=Counter()
    events=[]
    for stop in sorted({x+eps for x in critical for eps in (-.001,0.,.001)}):
        for initial,reachable,fresh,offered in product((False,True),repeat=4):
            j=0
            t=first
            photographed=0
            if initial and t<min(stop,s):
                j=1
                t+=m
                if t<stop:
                    t+=r
                    photographed=1
                    t+=.04
                    if fresh and reachable and offered and t<min(stop,s):
                        j=2
                        t+=m
                        if t<stop:
                            t+=r
                            photographed=2
            branch="past-bound" if stop>s else "normal"
            observed[branch,j]+=1
            if j==2 and not (photographed and reachable and fresh and offered and again<stop):
                raise ValueError("Anticipatory departure")
            if stop<=s and max(t,stop)>s+min(j,1)*(m+r)+.08+1.e-7:
                raise ValueError("Uncovered pending time")
            events.append((stop,j,photographed,t))
    return events,observed


def controls(snapshot,p,offer):
    _,b,goals,o,eligible=snapshot
    travel={k:v for k,v in goals.items()}
    modes=["direct","bounded"]
    tokens=[PendingSlot(EventBounds(o["move_bound"],o["photo_bound"],
               o["service_bound"],overlap=i==1),100.,101.2,101.2) for i in range(2)]
    states={k:[] for k in modes}
    for bits in legal_outcomes(p):
        route=instructions(p,bits,offer.later)
        cases=list(event_paths(route,offer.visits,travel,o,b.repair_available))
        for i,mode in enumerate(modes):
            local=dict(o,_pending_slot=tokens[i])
            target=Budget.maximum(z[2+i] for z in cases)
            r=cc.reserve({route},b,goals,local,offer)
            if not all(r[k]==getattr(target,k) for k in DIMS):
                raise ValueError("Bounds differ on a single branch")
            states[mode].append((bits,route,target,len(cases)))
    for mode,token in zip(modes,tokens):
        local=dict(o,_pending_slot=token)
        tests=states[mode]
        all_cases=Budget.maximum(x[2] for x in tests)
        independent=Budget.maximum(x[2] for x in tests if sum(x[0])<=1)
        proof,calc,ms=evaluated((p,b,goals,local,eligible),offer,{x[1] for x in tests})
        if (calc!=all_cases or proof["ok"]!=all_cases.admits(b)
               or proof.get("atomic_visits")!=2 or proof["slot_until"]!=token.deadline):
            raise ValueError("Aggregate mismatch")
        yield dict(mode=mode,states=sum(x[3] for x in tests),admit=proof["ok"],
                 reason=proof["reason"],ms=ms,**independent.export("single"),
                 **all_cases.export("all"),**calc.export("joint"))


def check_bounds(path,prefix):
    if digest(Path("docs/FLEXED_V8_INFLIGHT_BOUND.md"))!=SEAL or digest(path)!=ARCHIVE:
        raise ValueError("Different experiment")
    before=lines(path)
    after=[]
    total=0
    for n in GROUPS:
        state=at_write(n)
        options=list(alternatives(state))
        former=[v for v in before if v["task"]==n]
        if [v["offer"] for v in former]!=[k.label for p,k in options]:
            raise ValueError("Changed set")
        for base,(plan,item) in zip(former,options):
            total+=1
            if len(item.visits)!=2:
                continue
            for r in controls(state,plan,item):
                if r["states"]!=base["states"]:
                    raise ValueError("Omitted a continuation")
                after.append(dict(task=n,option=item.label,prior=base["initial_ok"],
                    prior_seconds=base["joint_seconds"],prior_motion=base["joint_motion"],
                    remainder_s=base["remainder_s"],remainder_motion=base["remainder_motion"],
                    remainder_calls=base["remainder_calls"],offer=item.label,**r))
    if len(before)!=total or len(after)!=8:
        raise ValueError("Changed sample")
    save(prefix,"MODES",after)
    axes=[]
    for r in after:
        axes.extend(dict(mode=r["mode"],**u) for u in thresholds(r))
    save(prefix,"FRONTIER",axes)
    events,near=timeline(state[3])
    print("boundary",len(events),near)
    print("activation",[(r["task"],r["mode"],r["joint_seconds"],r["admit"]) for r in after])
    print("exposures",sum(v["states"] for v in after))


def historical_limits(prefix):
    """Count old stopped attempts as well as completed motions and services."""
    from scripts.flexed_v8_forward_history import FULL,root,read
    series={}
    def record(what,n,a,d,complete):
        if not 0<=d<float("inf"):
            raise ValueError("Bad archived interval")
        series.setdefault(what,[]).append((n,a,d,complete))
    for n in FULL:
        for a in ("original","srdrone","typefly","flexed"):
            ep=root(n)/a
            sealed=read(ep/"digests.json")
            def get(name):
                p=ep/("private/"+name+".jsonl")
                if sealed["private/"+name+".jsonl"]!=digest(p):
                    raise ValueError("Unsigned clock")
                return lines(p)
            start=None
            home=None
            for t in get("flight/flight"):
                event=t["event"]
                k=t.get("key","")
                back=event.startswith("move_") and (k=="H" or k.startswith("home-leg-"))
                if event in ("camera_start","move_start"):
                    if start is not None:
                        raise ValueError("Concurrent body")
                    start=(k,t["t"])
                    if back and home is None:
                        home=t["t"]
                if event in ("camera_end","move_end","move_failure"):
                    if start is None or k!=start[0]:
                        raise ValueError("Unassigned interval")
                    if back:
                        if k=="H" or event=="move_failure":
                            record("home",n,a,t["t"]-home,event=="move_end")
                            home=None
                    else:
                        op="camera" if event=="camera_end" else "via" if k.startswith("via-") else "direct"
                        record(op,n,a,t["t"]-start[1],event!="move_failure")
                    start=None
            if start is not None or home is not None:
                raise ValueError("Open motion")
            for j in get("robot/model_calls"):
                record("dispatch",n,a,j["return_monotonic_seconds"]-j["dispatched_monotonic_seconds"],
                       not bool(j.get("error")))
    table=[]
    for what,vals in series.items():
        spec=dict(home=22,camera=6,direct=9,via=9,dispatch=48)[what]
        for ok in (True,False):
            cells=[x for x in vals if x[3]==ok]
            if cells:
                top=max(cells,key=lambda r:r[2])
                table.append(dict(resource=what,completed=ok,traces=len(cells),bound_s=spec,
                        outside=sum(t[2]>spec for t in cells),peak_s=top[2],task=top[0],arm=top[1]))
    save(prefix,"HISTORY",table)
    print([(v["resource"],v["completed"],v["traces"],round(v["peak_s"],4)) for v in table])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    check_bounds(args.path,args.out)
    historical_limits(args.out)
