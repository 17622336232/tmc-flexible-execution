"""Resource oracle and fixed-clock diagnosis of the first mobile sweep.

No model or simulation service. Do not use labels or future durations for
selection. Verify every price only against data available at that prefix.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations_with_replacement,product
from pathlib import Path
from statistics import median

from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Costs,State
from research.flexed_v8.referee import read,lines
from research.flexed_v8.sweep import reserve,propose,paid
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data


def brute(order,positive,missing,opt,*,confirmed=(),settled=(),widths=None):
    """Simulate a fixed policy at the stage maxima, one body and one server.

    Each lost field consumes another response. Repeated failures of a single
    survey use the backup once, then only new physical views on the way back.
    """
    move=opt["move_bound"]
    check=opt["check_bound"]
    exposure=opt["photo_bound"]
    job=opt["service_bound"]
    release=opt["home_bound"]
    # Independent discrete-event clocks. At an exposure, issue if the
    # last item of this group was reached. Otherwise collect a spare
    # before departing. The body never shares a slot with another motion.
    outward=order[len(confirmed):]
    widths=widths or (2,)*(len(outward)//2)
    if sum(widths)!=len(outward) or min(widths)<1 or max(widths)>3:
        raise ValueError("Unavailable group")
    time=motion=server=0.
    count=0
    seen=0
    for width in widths:
        for offset in range(width):
            if seen:
                time+=move+check+exposure
                motion+=move
            if offset==width-1:
                if count:
                    time=max(time,server)+check
                server=time+job
                count+=1
            time+=exposure+check
            seen+=1
    time=max(time,server)+check
    # All surveys have actually been requested. While still at the final
    # station, present one distinct backup for each missing field.
    losses=Counter(missing)
    for key in outward:
        if losses[key]:
            time+=job+check
            count+=1
            losses[key]-=1
    at=order[-1]
    previous=False
    for station in reversed(order):
        due=[]
        if losses[station]:
            due.append(station)
        if station in positive and "D"+station[1:] not in settled:
            due.append("D"+station[1:])
        for target in due:
            # The decision to index the close-up follows the preceding
            # survey receipt in this walk. No movement is overlapped with
            # the pending positive on which its own permission depends.
            gap=abs(int(at[1:])-int(target[1:]))
            hops=(0 if target==at else max(1,gap+int(target.startswith("D"))))
            motion+=move*hops
            leg=hops*(move+check)+exposure
            if previous and gap<=1 and hops<=2:
                # Maximum retained shutter work before a preapproved leg.
                time+=max(0.,leg+3*(exposure+check)-job)
            else:
                time+=leg
            at=target
            previous=target.startswith("D")
            if not previous:
                losses[target]-=1
            # Each reinspection gets new physical evidence. Stationary
            # requests can keep shooting until the three-frame reserve.
            turns=losses[target]+1
            time+=turns*(job+check)
            count+=turns
    return time+release+exposure+job+2*check,motion+release,count+1


def oracle(opt,n=6):
    order=tuple("S"+str(k+1) for k in range(n))
    s=State(order,{},order[0],0.,710.,13,3,235.)
    proof=reserve(s,opt)
    limit=[proof["seconds"],proof["motion"],proof["sends"]]
    best=[0]*3
    failures=cases=0
    long=None
    for bits in product((False,True),repeat=n):
        pos=[k for k,b in zip(order,bits) if b]
        labels=order+tuple("D"+k[1:] for k in pos)
        for m in range(4):
            for missing in combinations_with_replacement(labels,m):
                actual=brute(order,pos,missing,opt)
                cases+=1
                if actual[0]>best[0]:
                    long=dict(positive_count=sum(bits),missing=missing)
                best=list(map(max,best,actual))
                if any(x>y for x,y in zip(actual,limit)):
                    failures+=1
    return dict(cases=cases,outside=failures,limit=limit,maxima=best,slowest=long)


def prefix(episode,opt):
    cfg=read(episode.parent/"registration.json")["config"]
    archive=read(episode/"digests.json")
    def get(path):
        file=episode/path
        if digest(file)!=archive[path]:
            raise ValueError("Damaged episode")
        return file
    calls=lines(get("private/robot/scheduler.jsonl"))
    opened=next(x for x in calls if x["event"]=="work-update")
    old=next(x for x in calls if x["event"]=="survey-choice")
    path=tuple(opened["scope"])
    if old["step"]!=2 or old["at"]!=path[0] or old["pending"]!=list(path):
        raise ValueError("Not an initial survey decision")
    flight=lines(get("private/flight/flight.jsonl"))
    begin=flight[0]
    reg=read(episode.parent/"registration.json")
    source=Path(cfg["history"])
    if digest(source)!=reg["files"][str(source)]:
        raise ValueError("Prior changed")
    history=read(source)
    c=Costs(begin["goals"],dict(history,leg_span=opt["leg_span"]))
    spent=0.
    for r in flight:
        if r["t"]>old["t"]:
            break
        if r["event"]=="move_start":
            start=r["t"]
        elif r["event"]=="move_end":
            spent+=r["t"]-start
            c.update("H",r["key"],spent)
        elif r["event"]=="camera_end":
            raw=read(get("private/flight/"+r["name"]+".json"))
            if digest(get("private/flight/"+r["name"]+".jpg"))!=r["sha256"] or raw["received"]>old["t"]:
                raise ValueError("Not a prior observation")
            c.update(r["key"],r["key"],0.,photo=raw["received"]-raw["camera_begin"])
    s=State(path,{},path[0],0.,begin["until"]-old["t"],cfg["per_arm"]-1,3,cfg["motion_budget"]-spent)
    now=propose(s,c,opt,"flexed",opened["on_owed"])
    rows=[]
    for setup,first in ((0.,21.5),(6.699,21.5),(6.699,5.5)):
        if not now["proof"]["ok"]:
            break
        check=paid(s,opt,now["proof"],packet=0,now=s.remaining-first-setup,
                   left=s.motion_left-9.,slots=s.sends-1,pending=True)
        rows.append(dict(assumed_setup=setup,assumed_first_leg_and_shots=first,admitted=check["ok"]))
    return dict(episode=episode.parent.name+"/"+episode.name,prior=digest(source),
                older=old["selected"],now=now,remaining=s.remaining,scenarios=rows)


def transfer():
    """The only dense trajectory with an unbroken original survey prefix."""
    ep=BASE/"row-pressure01"/"without-history"
    cfg=read(ep.parent/"registration.json")["config"]
    stats=audit(ep,cfg)
    jobs,body,_=clock_data(ep)
    fees=cfg["policy"]["compute_ms"]/1000.
    order=["S"+str(k) for k in range(1,7)]
    first={k:next(v for v in body if v[3]==k and v[2]=="photo") for k in order}
    legs=[next(v for v in body if v[3]==k and v[2]=="move") for k in order[1:]]
    calls=lines(ep/"private/robot/model_calls.jsonl")
    if ([r["input"]["geometry"]["station"] for r in calls[1:7]]!=order or
            not stats["passed"] or any(e[3].startswith("D") for e in body if e[0]<jobs[6][1])):
        raise ValueError("This replay only supports a complete unbroken survey")
    raw=jobs[6][1]-first[order[0]][1]
    times=[v["duration"] for v in read(cfg["history"])["adjacent_surveys"]]
    spares=[first[k][1]-first[k][0] for k in order]
    shifts=[v[1]-v[0]+p for v,p in zip(legs,spares[1:])]
    # Keep all original miscellaneous gaps and the actual ID phase intact.
    # Do not grant later ID movement or the benefit of fewer preparations.
    actual=sum(t[1]-t[0] for t in jobs[1:7])+sum(shifts)
    if raw<actual:
        raise ValueError("Overlap in the reference segment")
    terms=[]
    for q in (min(times),median(times),max(times)):
        payment=spares[0]+shifts[0]+max(q,sum(spares[1:3])+sum(shifts[1:3]))
        payment+=max(q,spares[3]+spares[4]+sum(shifts[3:]))+max(q,spares[5])
        saved=actual-payment-7*fees
        terms.append(dict(pair_s=q,baseline_s=stats["elapsed_s"],saving_s=saved,
                           retimed_s=stats["elapsed_s"]-saved,fraction=saved/stats["elapsed_s"]))
    return dict(scope="After-the-fact bound. Same real five inter-cabinet legs and six exposure times. Charge all six additional shutters, preserve every other interval. No claim about answers to unseen prompts.",terms=terms)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    arg=p.parse_args()
    if arg.out.exists():
        p.error("Existing output")
    policy=dict(read("config/flexed_v8_pressure_02.json")["policy"],sweep_pipeline=True,sweep_renew=True)
    evaluation=[oracle(policy,n) for n in (4,6)]
    candidates=[prefix(BASE/name,policy) for name in (
        "row-dev12/flexed","row-dev12/without-history","row-pressure01/without-history",
        "row-pressure02/without-history","row-pressure02/fixed-no-id-leg")]
    data=transfer()
    write(arg.out,dict(oracle=evaluation,states=candidates,model=data,code=digest(Path(__file__))))
    print(evaluation)
    for row in candidates:
        q=row["now"]
        print(row["episode"],q["selected"],row["remaining"],q.get("value",{}).get("gain_s"),[v["admitted"] for v in row["scenarios"]])
    print(data["terms"])
