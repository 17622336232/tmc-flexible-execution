"""Measure the first returned forward packet at an already reached third site.

No question after the cutoff is read. A request to approach one of the
positive sources is compared with finishing the sweep and coming back.
This is a decision and compute-time replay, never a changed task outcome.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from research.flexed_v8.history import digest,percentile
from research.flexed_v8.mobile import Costs,Ledger,State,shell
from research.flexed_v8.intent import Intention
from research.flexed_v8.referee import read
from research.flexed_v8 import recourse
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def reconstruct(ep):
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    sealed=read(ep/"digests.json")
    def check(src):
        if digest(src)!=sealed[str(src.relative_to(ep))]:
            raise ValueError("Source changed")
        return src
    history=Path(cfg["history"])
    if digest(history)!=reg["files"][str(history)]:
        raise ValueError("Prior changed")
    h=read(history)
    if any(ep.parent.name in k for k in h["sources"]):
        raise ValueError("Leaked current episode")
    opt=cfg["policy"]
    raw=ep/"private/robot"
    flight=ep/"private/flight"
    with check(flight/"flight.jsonl").open() as f:
        start=json.loads(next(f))
    costs=Costs(start["goals"],dict(h,leg_span=opt["leg_span"]))
    sites=tuple(k for k in start["goals"] if k.startswith("S"))
    ledger=Ledger(sites,start["epoch"])
    intent=Intention()
    with check(raw/"scheduler.jsonl").open() as journal,check(raw/"model_calls.jsonl").open() as calls:
        for i,line in enumerate(calls,1):
            q=json.loads(line)
            offer=intent
            facts=ledger.facts
            if q.get("error"):
                break
            advance=None
            for ev in map(json.loads,journal):
                if ev["event"]=="advance" and ev["step"]==i:
                    advance=ev
                if ev["event"]=="receipt":
                    if ev["call"]!=i:
                        raise ValueError("Out of order")
                    break
            else:
                raise ValueError("Missing logged receipt")
            shown={k:read(check(raw/(k+".json"))) for k in ev["source_ids"]}
            for token,meta in shown.items():
                if (meta["sha256"]!=digest(check(raw/(token+".jpg"))) or meta["sha256"] not in q["image_sha256"]
                        or meta["received"]>q["dispatched_monotonic_seconds"]):
                    raise ValueError("Unbound source")
            output=q["output"]
            accepted=ledger.accept(output,shown,ev["t"])
            intent=offer.update(sites,output,ledger.facts,ledger.conflict)
            ledger.offer=intent.order
            if accepted!=ev["accepted"] or list(intent.order)!=ev["offer"]:
                raise ValueError("Accepted fields differ")
            packet=q["input"].get("pending_surveys")
            if not packet:
                current=q["input"]["geometry"]["station"]
                if current in accepted and not q["input"].get("pending_details") and not q["input"].get("pending_recheck"):
                    costs.feedback.append((current,q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                                       if cfg["policy"].get("dispatch_clock") else q["wall_seconds"]))
                continue
            if not advance:
                return None
            with check(flight/"flight.jsonl").open() as telemetry:
                location="H"
                motion=0.
                for event in map(json.loads,telemetry):
                    if event["event"]=="move_start":
                        t=event["t"]
                    if event["event"]=="move_end":
                        duration=event["t"]-t
                        motion+=duration
                        costs.update(location,event["key"],duration)
                        location=event["key"]
                    if event["event"]!="camera_end":
                        continue
                    photo=read(check(flight/(event["name"]+".json")))
                    costs.update(location,location,0.,photo=photo["received"]-photo["camera_begin"])
                    if event["t"]>=advance["t"] and event["key"]==advance["site"]:
                        break
                else:
                    return None
            blob=check(flight/(event["name"]+".jpg")).read_bytes()
            if sha256(blob).hexdigest()!=photo["sha256"] or photo["key"]!=location:
                raise ValueError("Invalid third exposure")
            held=(dict(photo,exposure=event["name"],data=blob),{})
            now=max(ev["t"],event["t"])
            state=State(intent.order,ledger.facts,location,0.,start["until"]-now,
                        cfg["per_arm"]-i,len(q["image_sha256"]),cfg["motion_budget"]-motion,
                        verified_finish=intent.on_finish)
            return dict(state=state,goal=(output.get("action") or {}).get("goal"),opt=opt,
                        offer=offer,intent=intent,old=facts,ledger=ledger,held=held,reply=output,step=i,
                        packet=packet,advance=advance,costs=costs,accepted=accepted)
    return None


def decision_before_first_packet(ep,*,state_only=False):
    """Reconstruct a formerly admitted pair without reading its response."""
    from research.flexed_v8.pair_schedule import select
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    seal=read(ep/"digests.json")
    def check(p):
        if digest(p)!=seal[str(p.relative_to(ep))]:
            raise ValueError("Changed file in dispatch prefix")
        return p
    root=ep/"private/robot"
    raw=ep/"private/flight"
    history=Path(cfg["history"])
    if digest(history)!=reg["files"][str(history)]:
        raise ValueError("Changed earlier history")
    with check(root/"scheduler.jsonl").open() as events:
        seen={}
        for r in map(json.loads,events):
            if r["event"]=="receipt":
                seen[r["call"]]=r
            if r["event"]=="survey-choice" and r["selected"]=="combine":
                choice=r
                break
        else:
            return None
    step=choice["step"]
    with check(raw/"flight.jsonl").open() as stream:
        start=json.loads(next(stream))
        goals=start["goals"]
        motion=0.
        at="H"
        policy=cfg["policy"]
        costs=Costs(goals,dict(read(history),leg_span=policy["leg_span"]))
        for r in map(json.loads,stream):
            if r["t"]>choice["t"]:
                break
            if r["event"]=="move_start":
                tick=r["t"]
            if r["event"]=="move_end":
                motion+=r["t"]-tick
                costs.update(at,r["key"],r["t"]-tick)
                at=r["key"]
            if r["event"]=="camera_end":
                frame=read(check(raw/(r["name"]+".json")))
                costs.update(at,at,0.,photo=frame["received"]-frame["camera_begin"])
                if r["name"]==choice["first"]:
                    break
        if r.get("name")!=choice["first"] or at!=choice["at"] or frame["epoch"]!=start["epoch"]:
            raise ValueError("The actual held picture was not found")
    ledger=Ledger(tuple(k for k in goals if k.startswith("S")),start["epoch"])
    intent=Intention()
    with check(root/"model_calls.jsonl").open() as calls:
        for i in range(1,step):
            q=json.loads(next(calls))
            if q["return_monotonic_seconds"]>choice["t"] or seen[i]["t"]>choice["t"]:
                raise ValueError("A future answer entered the decision")
            shown={key:read(check(root/(key+".json"))) for key in seen[i]["source_ids"]}
            if any(source["sha256"] not in q["image_sha256"] for source in shown.values()):
                raise ValueError("Unknown photograph")
            added=ledger.accept(q["output"],shown,seen[i]["t"])
            if added!=seen[i]["accepted"]:
                raise ValueError("Changed observations")
            intent=intent.update(ledger.sites,q["output"],ledger.facts,ledger.conflict)
            current=q["input"]["geometry"]["station"]
            if (current in added and not q["input"].get("pending_surveys") and
                    not q["input"].get("pending_details") and not q["input"].get("pending_recheck")):
                costs.feedback.append((current,q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                                       if cfg["policy"].get("dispatch_clock") else q["wall_seconds"]))
    s=State(intent.order,ledger.facts,at,0.,start["until"]-choice["t"],cfg["per_arm"]-step+1,
            3,cfg["motion_budget"]-motion,verified_finish=intent.on_finish)
    if s.work()!=choice["pending"]:
        raise ValueError("Outstanding requirements changed")
    if state_only:
        return s,costs,policy,intent
    was=select(s,costs,policy,ep.name,can_redirect=intent.on_owed)
    proposed=select(s,costs,dict(policy,packet_routing=True),ep.name,can_redirect=intent.on_owed)
    return dict(step=step,earlier_calls=step-1,current=s.at,redirect=intent.on_owed,
                recorded=choice["why"],policy=was,alternative=proposed)


def benchmark(ep,n):
    pos=reconstruct(ep)
    if not pos:
        return dict(arm=ep.name,status="no-packet-and-held-image")
    s=pos["state"]
    goal=pos["goal"]
    pair=pos["packet"]
    sites=[k["station"] for k in pair]
    info=dict(arm=ep.name,cutoff=pos["step"],fields=sites,at=s.at,goal=goal,
              remaining=s.remaining,motion=s.motion_left,sends=s.sends,earlier_owed=pos["offer"].on_owed,
              after_owed=pos["intent"].on_owed,selected_when_waiting=pos["advance"]["selected"],
              accepted=pos["accepted"],source=digest(ep/"digests.json"))
    if not (isinstance(goal,str) and goal.startswith("D") and shell(goal) in sites and
            s.facts.get(shell(goal)) is True and goal not in s.facts):
        return dict(info,status="no-newly-requested-release")
    info.update(status="decision",position=sites.index(shell(goal))+1,old_at=sites[-1],
                earlier_rule_would_cover=goal=="D"+sites[-1][1:])
    opt=pos["opt"]
    costs=pos["costs"]
    def one():
        costs.cache.clear()
        costs.read_cache.clear()
        return recourse.decide(s,goal,costs,opt,"flexed")
    attempts=[one() for _ in range(n)]
    ok=[v for v in attempts if v["why"]!="calculation-limit"]
    values=[1000*v["compute_s"] for v in attempts]
    info.update(measurements_ms=values,median_ms=median(values),p95_ms=percentile(values,.95),
                over_budget=len(attempts)-len(ok),first_complete=ok[0] if ok else None)
    base=recourse.timing(costs,3,opt["min_rows"])
    if base:
        scenarios=[]
        for path in recourse.paths(s):
            values={mode:recourse.price_route(s,goal,costs,opt,path,base["median"],mode)
                    for mode in ("joint","separate","later")}
            scenarios.append(dict(assumed=path[2],route_times=values,
                joint_minus_later=values["joint"][0]-values["later"][0]))
        info.update(scenarios=scenarios,reference_seconds=base["median"])
    return info


def main():
    ap=ArgumentParser()
    ap.add_argument("episodes",nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--repeats",type=int,default=12)
    a=ap.parse_args()
    if not 1<=a.repeats<=100:
        raise ValueError("Bounded benchmark required")
    result=[]
    for name in a.episodes:
        ep=BASE/name
        info=benchmark(ep,a.repeats)
        info["group"]=ep.parent.name
        info["before"]=decision_before_first_packet(ep)
        result.append(info)
        print(info["group"],info["arm"],info["status"],info.get("median_ms"),info.get("over_budget"),
              info.get("first_complete"))
    write(a.out,dict(program=digest(Path(__file__)),pricing=digest(Path(recourse.__file__)),
         rows=result,scope="At the first real packet result and held exposure. Pricing is hypothetical unless separately released. No dispatch or imputed answers."))


if __name__=="__main__":
    main()
