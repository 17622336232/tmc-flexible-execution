"""No dispatch. Test readiness, earlier reply prefixes and paired physical clocks."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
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
            for _ in range(max(1,abs(int(position[1:])-int(k[1:])))):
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
                        trial=replace(u,remaining=limits[0],motion_left=limits[1],sends=limits[2])
                        result=capacity(trial,asked,opt)["ok"]
                        def accepts(b):
                            return all(x<=y for x,y in zip(b,limits))
                        allowed=all(map(accepts,rows.values()))
                        individually=all(accepts(x) for b,x in rows.items() if sum(b)<=1)
                        bad+=result and not allowed
                        miss+=allowed and not result
                        solo+=individually and not allowed
                        checks+=1
    return dict(contexts=samples,checks=checks,false_accept=bad,false_reject=miss,
                per_item_false_accept=solo)


def prefix(ep,opt):
    """Stop when the next issued action would first be reconsidered. Use prior 04 only."""
    cfg=read(ep.parent/"registration.json")["config"]
    manifest=read(ep/"digests.json")
    flight=ep/"private/flight"
    robot=ep/"private/robot"
    for f in (robot/"model_calls.jsonl",robot/"scheduler.jsonl",flight/"flight.jsonl"):
        if digest(f)!=manifest[str(f.relative_to(ep))]:
            raise ValueError("Historical source changed")
    history=read(cfg["history"])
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
            if at in accepted:
                costs.feedback.append((at,current["wall_seconds"]))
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
            actual=test(prev,spec)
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


def main():
    ap=ArgumentParser()
    ap.add_argument("--config",type=Path,default=CFG)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    cfg=read(args.config)
    opt=cfg["policy"]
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
