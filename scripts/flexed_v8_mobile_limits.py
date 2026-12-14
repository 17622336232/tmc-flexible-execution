"""Cross-check V8 timing/resource bounds and six-bay release choices offline."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path
from statistics import mean,median
from research.flexed_v8.history import digest,percentile
from research.flexed_v8.inbound import capacity
from research.flexed_v8.mobile import Costs, State, detail, shell
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_mechanism import ROOT,simulate,ROLES
from scripts.flexed_v8_diagnostics import write

CFG=Path("config/flexed_v8_mobile_04.json")


def enumerate_recoursed(state,target,opts,labels):
    """Independent two-clock replay of the resource witness at upper durations."""
    m=opts["move_bound"]
    a=opts["service_bound"]
    p=opts["photo_bound"]
    h=opts["home_bound"]
    v=opts["check_bound"]
    now=travel=0.
    leg=0
    requests=0
    recovery=2
    facts=dict(state.facts)
    current=state.at
    queue=[target]+[k for k in state.order if k not in (target,current) and k not in facts]
    def transit(k,first=False,*,may_advance=True):
        nonlocal travel,leg,recovery
        if k[0]=="D" and facts.get(shell(k)) is not True:
            raise ValueError("Movement before a positive release")
        leg=1
        if not first:
            # Traverse aligned fronts, then enter the close-up position.
            across=len(range(min(int(current[1:]),int(k[1:])),max(int(current[1:]),int(k[1:]))))
            leg=max(1,across+int(k[0]=="D"))
        if may_advance and (leg==1 or (current[0]+k[0]=="DD" and leg==2)):
            across=abs(int(current[1:])-int(k[1:]))
            recovery=max(recovery,max(1,across+int(current[0]=="D"))+max(1,across+int(k[0]=="D")))
        travel+=m*leg
        return (m+v)*leg+p
    def readout(k):
        if k[0]=="D":
            if facts.get(shell(k)) is not True:
                raise ValueError("Unauthorized read")
            facts[k]="synthetic ID read"
        else:
            facts[k]=labels[k]
    first=True
    while True:
        pending=now+(max(0.,a-state.age) if first else a)
        requests+=int(not first)
        if not queue:
            now=pending+v
            readout(current)
            break
        following=queue.pop(0)
        movement=transit(following,first)
        end=(now if leg==1 else pending)+movement
        now=max(end,pending)+v
        readout(current)
        current=following
        first=False
    missing=[detail(k) for k in sorted(state.order,key=lambda x:int(x[1:]),reverse=True)
             if facts[k] and detail(k) not in facts]
    if missing:
        nxt=missing.pop(0)
        now+=transit(nxt,may_advance=False)
        current=nxt
        while True:
            pending=now+a
            requests+=1
            if not missing:
                now=pending+v
                readout(current)
                break
            nxt=missing.pop(0)
            movement=transit(nxt)
            end=(now if leg in (1,2) else pending)+movement
            now=max(end,pending)+v
            readout(current)
            current=nxt
    if any(k not in facts or (facts[k] and detail(k) not in facts) for k in state.order):
        raise ValueError("Unfinished claim at home")
    # Insert one permitted recovery and then a final submission at H.
    now+=recovery*(m+v)+2*p+a+2*v
    now+=h+p+a+2*v
    return now,travel+h+recovery*m,requests+2


def limits(options,verified_finish=False):
    contexts=checks=unsafe=missed=individual=accepted=0
    examples=[]
    for n in (3,6):
        seq=tuple("S%d"%(i+1) for i in range(n))
        for index in range(n):
            for past in product((False,True),repeat=index):
                s=State(seq,dict(zip(seq,past)),seq[index],.05,2000.,20,3,500.,verified_finish=verified_finish)
                remaining=[k for k in s.work() if k!=s.at]
                if not remaining:
                    continue
                target=remaining[0]
                possible=seq[index:]
                loads={bits:enumerate_recoursed(s,target,options,dict(zip(possible,bits)))
                       for bits in product((False,True),repeat=len(possible))}
                top=tuple(map(max,zip(*loads.values())))
                proof=capacity(s,target,options)
                actual=(proof["seconds"],proof["motion"],proof["sends"])
                if any(abs(x-y)>1e-6 for x,y in zip(actual,top)):
                    raise ValueError("Non-equivalent witness timing")
                contexts+=1
                # Test each limit separately on both sides of its exact boundary.
                for j in range(3):
                    for change in (-1,0,1):
                        values=list(top)
                        values[j]+=change
                        for other in (0,1):
                            if j!=other:
                                values[other]+=.001
                        u=replace(s,remaining=values[0],motion_left=values[1],sends=values[2])
                        admitted=capacity(u,target,options)["ok"]
                        ok=lambda row:row[0]<values[0] and row[1]<values[1] and row[2]<=values[2]
                        joint=all(map(ok,loads.values()))
                        solo=all(ok(row) for bits,row in loads.items() if sum(bits)<=1)
                        if len(examples)<3 and solo and not joint:
                            examples.append(dict(state=vars(s),next=target,limits=values,worst=top))
                        checks+=1
                        unsafe+=int(admitted and not joint)
                        missed+=int(not admitted and joint)
                        individual+=int(solo and not joint)
                        accepted+=int(admitted)
    return dict(states=contexts,decisions=checks,admitted=accepted,unsafe=unsafe,
                lost=missed,individual_false_positive=individual,examples=examples)


def release_check():
    from research.flexed_v8.mobile import Ledger
    from research.flexed_v8.mobile_execution import unique_closeup
    folder=ROOT/"row-dev03"
    findings=[]
    for arm in ("common","flexed","without-history","prefetch"):
        r=folder/arm/"private/robot"
        calls=lines(r/"model_calls.jsonl")
        events=lines(r/"scheduler.jsonl")
        epoch=read(r/"onboard_0001.json")["epoch"]
        ledger=Ledger(("S1","S2","S3"),epoch)
        for i,req in enumerate(calls):
            record=req.get("output") or {}
            receipt=next(t for t in events if t["event"]=="receipt" and t["call"]==i+1)
            before=ledger.facts
            offer=ledger.offer
            attached={p:read(r/(p+".json")) for p in receipt["source_ids"]}
            if any(v["sha256"] not in req["image_sha256"] for v in attached.values()):
                raise ValueError("Wrong historical photo")
            ledger.accept(record,attached,receipt["t"])
            key=req["input"]["geometry"]["station"]
            pic=req["input"]["current_image_id"]
            candidate=unique_closeup(ledger,offer,before,key,pic,record)
            if candidate:
                # Only now inspect the following historical event.
                later=calls[i+1]
                observed=later.get("output") or {}
                g=observed.get("action") or {}
                findings.append(dict(method=arm,call=i+1,offer=candidate,match=g.get("type")=="move"
                    and g.get("goal")==candidate,extra_semantics=bool(observed.get("records")),
                    next_service=later["return_monotonic_seconds"]-later["dispatched_monotonic_seconds"]))
    return findings


def simulation(cfg,verified_finish=False):
    history=read(cfg["history"])
    goals=lines(ROOT/"row-cal05/simulation/private/robot/flight.jsonl")[0]["goals"]
    costs=Costs(goals,dict(history,leg_span=cfg["policy"]["leg_span"]))
    clocks=[r["duration"] for r in history["service"] if r["ok"] and r["phase"]=="continuation"]
    levels=[percentile(clocks,k) for k in (.1,.5,.9)]
    entry=median(r["duration"] for r in history["service"] if r["ok"] and r["phase"]=="entry")
    timings=[]
    result={}
    for variant in ("serial-bound","inbound-bound"):
        opt=dict(cfg,policy=dict(cfg["policy"],inbound_recourse=variant=="inbound-bound"))
        cache={}
        table={}
        for m in ROLES:
            # The actor never receives this distribution, only terminal replies.
            scenarios=[simulate(m,costs,opt,tuple("S%d"%i for i in pair),s,cache,entry,timings,6,verified_finish=verified_finish)
                       for pair in combinations(range(1,7),2) for s in levels]
            table[m]=dict(rows=scenarios,cost=mean(v["restricted"] for v in scenarios),
                          wait=mean(v["wait_s"] for v in scenarios),
                          pass_count=sum(v["passed"] for v in scenarios))
        result[variant]=table
    return dict(roles=result,compute_p95_ms=1000*percentile(timings,.95),levels=levels,
           interpretation="45 synthetic contexts. Fixed latency per context, synthetic complete replies and calibrated travel. Direct action availability assumed, no map rejections or GPT outcomes inferred.")


def main():
    parser=ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--config",type=Path,default=CFG)
    parser.add_argument("--standing",action="store_true")
    args=parser.parse_args()
    cfg=read(args.config)
    if args.standing and not cfg['policy'].get('standing_offer'):
        raise ValueError('Explicit authority requires its matching protocol')
    audit=limits(cfg["policy"],args.standing)
    print({k:v for k,v in audit.items() if k!="examples"})
    if audit["unsafe"] or audit["lost"]:
        raise ValueError("Mismatch against row enumeration")
    evidence=release_check()
    print(evidence)
    model=simulation(cfg,args.standing)
    for k,v in model["roles"].items():
        print(k,[(m,round(q["cost"],3)) for m,q in v.items()])
    print("p95 ms",model["compute_p95_ms"])
    write(args.out,dict(bounds=audit,simulation=model,releases=evidence,source=digest(Path(__file__)),
                        config=digest(args.config),standing=args.standing,history=digest(Path(cfg["history"]))))


if __name__=="__main__":
    main()
