"""No dispatch. Test readiness, earlier reply prefixes and paired physical clocks."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from hashlib import sha256
from pathlib import Path
from statistics import median
import json

from research.flexed_v8.history import digest,percentile
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Ledger,State,Costs,detail
from research.flexed_v8.recourse import capacity,eligible,decide
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write

ROOT=Path("outputs/flexed-v8")
CFG=Path("config/flexed_v8_mobile_06.json")


def explicit(state,opt,bits):
    """Independent upper-duration event expansion, with no overlapping skills."""
    ask,photo,move,home,v=[opt[s+"_bound"] for s in ("service","photo","move","home","check")]
    known=dict(state.facts)
    clock=v
    travel=sends=0
    position=state.at
    def obtain(k,already=False):
        nonlocal clock,travel,sends,position
        if k.startswith("D") and known.get("S"+k[1:]) is not True:
            raise AssertionError("Future result used for movement")
        if not already:
            for _ in range(max(1,abs(int(position[1:])-int(k[1:]))+int(k.startswith('D')))):
                clock+=move+v
                travel+=move
            position=k
            clock+=photo
        clock+=ask+v
        sends+=1
        known[k]=bits[k] if k.startswith("S") else "synthetic-read"
    obtain(state.at,True)
    for site in state.order:
        if site not in known:
            obtain(site)
    for k in sorted(state.order,key=lambda v:int(v[1:]),reverse=True):
        if known[k] and detail(k) not in known:
            obtain(detail(k))
    # One repeat, including flight out and back. Keep a final H read.
    for _ in range(2):
        clock+=move+photo+v
        travel+=move
    clock+=ask+2*v
    clock+=home+photo+ask+2*v
    return clock,travel+home,sends+2


def boundaries(opt):
    samples=checks=bad=miss=solo=0
    for n in (3,4,5,6):
        seq=tuple("S%d"%(i+1) for i in range(n))
        for j in range(2,n):
            for bits in product((False,True),repeat=j):
                known=dict(zip(seq,bits))
                if not any(bits[:-1]):
                    continue
                asked=detail(seq[bits.index(True)])
                u=State(seq,known,seq[j],0.,2000.,20,3,500.,verified_finish=True)
                rows={out:explicit(u,opt,dict(zip(seq[j:],out))) for out in product((False,True),repeat=n-j)}
                top=tuple(map(max,zip(*rows.values())))
                bound=capacity(u,asked,opt)
                proposal=bound["seconds"],bound["motion"],bound["sends"]
                if top!=proposal:
                    raise ValueError(("Different budget from explicit schedule",top,proposal))
                samples+=1
                for i in range(3):
                    for gap in (-1,0,1):
                        limits=list(top)
                        limits[i]+=gap
                        for j2 in (0,1):
                            if j2!=i:
                                limits[j2]+=.001
                        trial=replace(u,remaining=limits[0],motion_left=limits[1],sends=limits[2])
                        result=capacity(trial,asked,opt)["ok"]
                        def accepts(b):
                            return b[0]<limits[0] and b[1]<limits[1] and b[2]<=limits[2]
                        allowed=all(map(accepts,rows.values()))
                        individually=all(accepts(x) for b,x in rows.items() if sum(b)<=1)
                        bad+=result and not allowed
                        miss+=allowed and not result
                        solo+=individually and not allowed
                        checks+=1
    return dict(contexts=samples,checks=checks,false_accept=bad,false_reject=miss,
                per_item_false_accept=solo)


def prefix(ep,opt,*,state_only=False):
    """Read through a returned visit proposal and a held exposure. Use its frozen prior."""
    cfg=read(ep.parent/"registration.json")["config"]
    manifest=read(ep/"digests.json")
    flight=ep/"private/flight"
    robot=ep/"private/robot"
    for f in (robot/"model_calls.jsonl",robot/"scheduler.jsonl",flight/"flight.jsonl"):
        if digest(f)!=manifest[str(f.relative_to(ep))]:
            raise ValueError("Historical source changed")
    history=read(cfg["history"])
    if digest(Path(cfg["history"]))!=read(ep.parent/"registration.json")["files"][cfg["history"]]:
        raise ValueError("Earlier timing history drifted")
    if any(ep.parent.name in path for path in history["sources"]):
        raise ValueError("An evaluation group cannot be in its own prior")
    with (flight/"flight.jsonl").open() as fd:
        first=json.loads(next(fd))
    costs=Costs(first["goals"],dict(history,leg_span=opt["leg_span"]))
    sites=tuple(k for k in first["goals"] if k.startswith("S"))
    ledger=Ledger(sites,first["epoch"])
    spec=Intention()
    receipts={}
    pending={}
    with (robot/"model_calls.jsonl").open() as stream,(robot/"scheduler.jsonl").open() as journal:
        for i,row in enumerate(stream,1):
            current=json.loads(row)
            if current.get("error"):
                break
            for line in journal:
                event=json.loads(line)
                if event["event"]=="advance":
                    pending[event["step"]]=event
                if event["event"]=="receipt":
                    receipts[event["call"]]=event
                    if event["call"]==i:
                        break
            q=receipts[i]
            data=current["input"]
            output=current["output"]
            old=ledger.facts
            prev=spec
            shown={k:read(robot/(k+".json")) for k in q["source_ids"]}
            for key,meta in shown.items():
                if (meta["sha256"] not in current["image_sha256"] or
                    meta["sha256"]!=digest(robot/(key+".jpg")) or
                    meta["received"]>current["dispatched_monotonic_seconds"]):
                    raise ValueError("Unbound input")
            accepted=ledger.accept(output,shown,q["t"])
            spec=spec.update(sites,output,ledger.facts,ledger.conflict)
            ledger.offer=spec.order
            at=data["geometry"]["station"]
            if at in accepted and not any(data.get(k) for k in ("pending_surveys","pending_recheck","pending_details")):
                costs.feedback.append((at,current["return_monotonic_seconds"]-current["dispatched_monotonic_seconds"]
                                       if cfg["policy"].get("dispatch_clock") else current["wall_seconds"]))
            goal=(output.get("action") or {}).get("goal")
            if (not isinstance(goal,str) or not goal.startswith("D") or not old.get("S"+goal[1:]) or goal in old
                    or i not in pending or not pending[i]["site"].startswith("S")):
                continue
            shot=pending[i]
            travel=0.
            pos="H"
            with (flight/"flight.jsonl").open() as events:
                for record in map(json.loads,events):
                    if record["event"]=="move_start":
                        start=record["t"]
                    if record["event"]=="move_end":
                        dt=record["t"]-start
                        travel+=dt
                        costs.update(pos,record["key"],dt)
                        pos=record["key"]
                    if record["event"]=="camera_start":
                        shutter=record["t"]
                    if record["event"]!="camera_end":
                        continue
                    costs.update(pos,pos,0.,photo=record["t"]-shutter)
                    if record["t"]>=shot["t"] and record["key"]==shot["site"]:
                        break
                else:
                    raise ValueError("No held exposure")
            key=record["name"]
            blob=(flight/(key+".jpg")).read_bytes()
            obs=dict(read(flight/(key+".json")),exposure=key,data=blob)
            now=max(record["t"],q["t"])
            s=State(spec.order,ledger.facts,pos,0.,first["until"]-now,cfg["per_arm"]-i,
                    len(current["image_sha256"]),cfg["motion_budget"]-travel,
                    verified_finish=spec.on_finish)
            test=lambda a,b:eligible(a,b,old,ledger,goal,at,(obs,{}),output)
            actual=test(prev,spec) and (output.get("action") or {}).get("immediate") is not True
            if state_only:
                if (obs["sha256"]!=sha256(blob).hexdigest() or obs["epoch"]!=first["epoch"]
                        or obs["key"]!=pos or obs["received"]>now or accepted!=q["accepted"]
                        or list(spec.order)!=q["offer"]):
                    raise ValueError("Changed held source or release scope")
                return dict(state=s,authority=actual,goal=goal,costs=costs,receipt=i,exposure=key,
                            digest=digest(flight/(key+".jpg")),intent=spec,old=prev,ledger=ledger,
                            reply=output,opening=old,at=at,held=obs,views=data["view_history"])
            hypothetical=test(replace(prev,on_owed=True),replace(spec,on_owed=True))
            return dict(arm=ep.name,through=i,site=pos,held_exposure=key,owed=goal,
                        actual_authority=actual,hypothetical_grant=hypothetical,
                        prior=Path(cfg["history"]).name,
                        decision_if_authorized=decide(s,goal,costs,opt,"flexed") if hypothetical else None)
    return None


def probe_stats(n):
    ep=ROOT/("row-cal%02d"%n)/"simulation"
    r=read(ep/"probe.json")
    if not r["complete"] or r["sends"]:
        raise ValueError("Expected a completed camera-only reference")
    events=lines(ep/"private/robot/flight.jsonl")
    times={q["key"]:q["t"] for q in events if q["event"]=="camera_end"}
    times.update({q["key"]:q["t"] for q in events if q["event"]=="move_end" and q["key"].startswith("via-")})
    times["H"]=events[-1]["t"]
    return times,r["seconds"]


def sensitivity(opt):
    """From S4 through H. Timings only, no imputed future answers.

    Use the same four other assumptions for both routes: current S4 already
    photographed, S5 turns positive, S6 returns negative, usable replies.
    D5 can overlap S6 only because S5 has already returned. D2 has been
    released before both trajectories. Do not overlap a multi-leg return.
    """
    a,first=probe_stats(6)
    b,last=probe_stats(7)
    check=opt["compute_ms"]/1000
    results=[]
    for s in (3.5,6.,9.):
        def continuation(y):
            return (max(s,check+y["S6"]-y["S5"])+max(s,check+y["D5"]-y["S6"])+s)
        # The reread path gives the existing controller a free historical view
        # at the waypoint, without adding shutter time to the reference.
        lead=a["D2"]-a["S4"]+max(s,check+a["via-S4"]-a["D2"])
        last_leg=continuation(a)+a["H"]-a["D5"]
        joint=lead+(a["S5"]-a["via-S4"])+last_leg
        distinct=lead+max(s,check+a["S5"]-a["via-S4"])+last_leg
        later=check+max(s,check+b["S5"]-b["S4"])+continuation(b)+(b["D2"]-b["D5"])+s+b["H"]-b["D2"]
        results.append(dict(service=s,joint=joint,distinct=distinct,later=later,
                            saved_vs_joint=joint-later,saved_vs_separate=distinct-later))
    return dict(direct_camera_s=first,return_camera_s=last,from_s4=results)


def sweep(cfg):
    source=read(cfg["history"])
    opt=cfg["policy"]
    frame=lines(ROOT/"row-cal07/simulation/private/robot/flight.jsonl")[0]
    costs=Costs(frame["goals"],dict(source,leg_span=opt["leg_span"]))
    seq=tuple(k for k in frame["goals"] if k.startswith("S"))
    rows=[]
    for j in range(2,len(seq)):
        for i in range(j-1):
            # One older confirmed positive. No unavailable image outcome is
            # supplied to the decision. The budgets are controlled stress cases.
            facts={k:k==seq[i] for k in seq[:j]}
            s=State(seq,facts,seq[j],0.,680.,11,3,220.,verified_finish=True)
            ask=detail(seq[i])
            fixed=decide(s,ask,costs,opt,"without-history")
            nominal=decide(s,ask,costs,dict(opt,stable_recourse=False),"flexed")
            chosen=decide(s,ask,costs,opt,"flexed")
            rows.append(dict(site=s.at,owed=ask,fixed=fixed["selected"],nominal=nominal.get("gain_s"),
                      nominal_choice=nominal["selected"],choice=chosen["selected"],why=chosen["why"],
                      bound=chosen.get("gain_s"),influence=chosen.get("dropped_run_passes"),
                      matched=chosen.get("support",{}).get("blocks"),ms=chosen["compute_s"]*1000))
    return rows


def pair_boundaries(opt):
    """Event replay of the full loss of both answers at both decision boundaries."""
    from scripts.flexed_v8_mobile_limits import enumerate_recoursed
    from research.flexed_v8.pair_schedule import capacity as packet
    current=checks=lost=unsafe=naive=0
    m,p,a,c=(opt[x+"_bound"] for x in ("move","photo","service","check"))
    for count in (3,4,5,6):
        order=tuple("S%d"%(i+1) for i in range(count))
        for i in range(count-2):
            for settled in product((False,True),repeat=i):
                first,second,third=order[i:i+3]
                for sent in (False,True):
                    base=State(order,dict(zip(order,settled)),first,0.,3000.,30,3,500.)
                    s=replace(base,at=second if sent else first,age=3. if sent else 0.)
                    # Price a paid first exposure, the actual pending read, and
                    # two missing outcomes. Lose all progress from the pair.
                    clock=flight=asks=0
                    if not sent:
                        clock+=m+p+c
                        flight+=m
                        asks+=1
                    done=clock+a-s.age
                    clock+=m+p+c
                    flight+=m
                    clock=max(clock,done)+c
                    for hop in (second,first):
                        clock+=m+c
                        flight+=m
                    clock+=p+c
                    asks+=1  # the replay below counts the first recovery as already sent
                    cases={}
                    for bits in product((False,True),repeat=count-i):
                        t0,f0,n0=enumerate_recoursed(base,second,opt,dict(zip(order[i:],bits)))
                        cases[bits]=(clock+t0,flight+f0,asks+n0)
                    worst=tuple(map(max,zip(*cases.values())))
                    proof=packet(s,opt,sent=sent)
                    predicted=proof["seconds"],proof["motion"],proof["sends"]
                    if worst!=predicted:
                        raise ValueError(("Unequal contingency budgets",worst,predicted))
                    current+=1
                    for axis,gap in product(range(3),(-1,0,1)):
                        limit=list(worst)
                        limit[axis]+=gap
                        trial=replace(s,remaining=limit[0],motion_left=limit[1],sends=limit[2])
                        chosen=packet(trial,opt,sent=sent)["ok"]
                        def passes(v):
                            return all(x<=cap for x,cap in zip(v,limit))
                        all_ok=all(map(passes,cases.values()))
                        single=all(passes(v) for bits,v in cases.items() if sum(bits)<=1)
                        checks+=1
                        lost+=all_ok and not chosen
                        unsafe+=not all_ok and chosen
                        naive+=single and not all_ok
    return dict(contexts=current,checks=checks,unsafe=unsafe,lost=lost,per_item_false_accept=naive)


def paired_photos(opt):
    """Assess a choice neighborhood, not imputed successful counterfactual missions."""
    from scripts.flexed_v8_mobile_clocks import clock_data
    from scripts.flexed_v8_mobile_pairs import ROOT as calibration,TRIAL
    jobs,body,_=clock_data(TRIAL)
    calls=lines(TRIAL/"private/robot/model_calls.jsonl")
    results=[]
    for row in read(calibration/"summary.json"):
        code=row["pair"]
        i=int(code[1])
        first="S%d"%i
        second="S%d"%(i+1)
        next_site="S%d"%(i+2)
        if not row["strict"] or next_site not in calls[0]["input"]["scene_conditions"]["service_poses"]:
            results.append(dict(pair=code,why="unsupported-or-no-common-survey"))
            continue
        a,b=jobs[i],jobs[i+1]
        if any(calls[q[3]-1]["input"]["geometry"]["station"]!=id_
               for q,id_ in ((a,first),(b,second))):
            raise ValueError("Unaligned raw questions")
        def segment(q,k):
            end=next(e for start,e,kind,site in body if kind=="photo" and site==k and start>q[0])
            if end>q[1]:
                raise ValueError("Unobserved simultaneous job")
            return end-q[0]
        leg=segment(a,second)
        next_leg=segment(b,next_site)
        original=max(a[1]-a[0],leg)+max(b[1]-b[0],next_leg)
        joined=leg+max(row["elapsed"],next_leg)
        results.append(dict(pair=code,single=original,paired=joined,saved_s=original-joined,
                            saved_after_check_s=original-joined-opt["compute_ms"]/1000))
    return results


def transit_costs():
    """An existing admitted stop while a final survey is unresolved.

    The calibration is later than group 07. This estimates a new engineering
    alternative. It cannot be credited as an executed online decision.
    """
    from research.flexed_v8.mobile import histories
    from scripts.flexed_v8_mobile_profile import replay
    folder=ROOT/"row-cal08/simulation"
    entry=read(folder/"probe.json")
    reference=ROOT/"row-dev07/without-merge"
    if entry["sends"] or not entry["complete"]:
        raise ValueError("Not a complete movement-only calibration")
    flight=lines(folder/"private/robot/flight.jsonl")
    movements=[]
    current=None
    prev="H"
    for row in flight:
        if row["event"]=="move_start":
            current=row
        if row["event"]=="move_end":
            if current["key"]!=row["key"]:
                raise ValueError("Motion pair mismatch")
            movements.append((prev,row["key"],row["t"]-current["t"]))
            prev=row["key"]
    def cost(a,b):
        return median([dt for x,y,dt in movements if x==a and y==b])
    advance=cost("S6","S4")
    homeward=advance+cost("S4","S6")
    direct=advance+cost("S4","D6")-cost("S6","D6")
    opts,state,prices,record=replay(reference,7)
    if state.at!="S6" or record["target"]!="D2" or state.facts.get("S2") is not True:
        raise ValueError("Different released transfer")
    historical=[]
    for directory in sorted(ROOT.glob("row-dev??")):
        if directory.name>"row-dev07":
            continue
        cfg=read(directory/"registration.json")["config"]
        for arm in cfg["order"]:
            ep=directory/arm
            if arm in ("original","typefly","srdrone") or not (ep/"digests.json").exists():
                continue
            for call in lines(ep/"private/robot/model_calls.jsonl"):
                q=call["input"]
                result=call.get("output") or {}
                if not q["geometry"]["station"].startswith("S"):
                    continue
                if any(item.get("facts",{}).get("cracked") is True and item.get("evidence_image_id")==q["current_image_id"]
                       for item in result.get("records",[])):
                    a=result.get("action") or {}
                    historical.append(dict(group=directory.name,method=arm,action=a.get("type"),
                                     immediate=(a.get("goal")=="D"+q["geometry"]["station"][1:])))
    samples=[]
    for age in (0.,1.,2.,3.,4.,5.,6.,8.):
        scenarios=histories(replace(state,age=age),prices,opts)
        if not scenarios:
            continue
        def gains(penalty):
            return {k:sum(v.weight*(min(advance,v.duration-age)-penalty*int(v.outcome[0])) for v in group)
                    /sum(v.weight for v in group)-opts["compute_ms"]/1000 for k,group in scenarios.items()}
        favorable=gains(direct)
        conservative=gains(homeward)
        samples.append(dict(request_age=age,groups=len(scenarios),direct_if_explicit=min(favorable.values()),
                        restore_if_record=min(conservative.values()),
                        restored_worst=min(conservative,key=conservative.get)))
    return dict(advance_s=advance,direct_detour_s=direct,restore_detour_s=homeward,
                positive_actions=historical,sensitivity=samples,calibration=digest(folder/"probe.json"),
                scope="Upper gains on a fixed suffix. Omissions or other conflicts can make the advance less valuable.")


def main():
    ap=ArgumentParser()
    ap.add_argument("--config",type=Path,default=CFG)
    ap.add_argument("--transit",action="store_true")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.transit:
        r=transit_costs()
        write(args.out,dict(r,source=digest(Path(__file__))))
        print("positive actions",len(r["positive_actions"]),"record",sum(v["action"]=="record" for v in r["positive_actions"]))
        print({k:round(v,3) for k,v in r.items() if isinstance(v,float)})
        print([(v["request_age"],round(v["direct_if_explicit"],3),round(v["restore_if_record"],3)) for v in r["sensitivity"]])
        return
    cfg=read(args.config)
    opt=cfg["policy"]
    if opt.get("pair_survey"):
        checks=pair_boundaries(opt)
        actual=paired_photos(opt)
        write(args.out,dict(config=digest(args.config),controls=checks,paired_clock=actual,
                    history=digest(Path(cfg["history"])),program=digest(Path(__file__)),
                    code=digest(Path("research/flexed_v8/pair_schedule.py")),
                    scope="Controlled local windows with the next mandatory survey. Not whole mission savings."))
        print(checks,actual)
        if checks["unsafe"] or checks["lost"]:
            raise ValueError("Non-causal resource admission")
        return
    checks=boundaries(opt)
    earlier=[prefix(ROOT/"row-dev05"/m,opt) for m in ("prefetch","without-history","flexed")]
    timed=sensitivity(opt)
    cases=sweep(cfg)
    summary=dict(scope="Development only. No new transport or simulated labels imputed as receipts.",
                 controls=checks,earlier=earlier,sensitivity=timed,choices=cases,
                 code=digest(Path(__file__)),policy=digest(Path("research/flexed_v8/recourse.py")),
                 history=digest(Path(cfg["history"])),config=digest(args.config))
    write(args.out,summary)
    print(checks)
    for r in earlier:
        print(r["arm"],r["actual_authority"],r["hypothetical_grant"],r["decision_if_authorized"]["why"])
    print(timed)
    print("Elapsed ms",percentile([r["ms"] for r in cases],.95))
    for r in cases:
        print(r["site"],r["owed"],r["fixed"],r["choice"],r["why"],r["bound"],r["influence"])
    if checks["false_accept"] or checks["false_reject"]:
        raise ValueError("Non-equivalent forward schedule")


if __name__=="__main__":
    main()
