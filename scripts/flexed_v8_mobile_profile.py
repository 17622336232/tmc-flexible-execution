"""Rebuild a measured pre-dispatch state and benchmark the same decision.

No simulator, transport, current answer, controller instruction text or
scoring surface enters the timed function. Inputs are reconstructed from
resolved earlier calls, actual action clocks and the frozen prior.
"""
from argparse import ArgumentParser
from cProfile import Profile
from pathlib import Path
from pstats import Stats
from statistics import median
from time import perf_counter,process_time
import json

from research.flexed_v8 import mobile
from research.flexed_v8.history import digest,percentile
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def replay(ep,index):
    cfg=read(ep.parent/"registration.json")["config"]
    history=read(cfg["history"])
    manifest=read(ep/"digests.json")
    def sealed(path):
        if digest(path)!=manifest[str(path.relative_to(ep))]:
            raise ValueError("Modified archive")
        return path
    robot=ep/"private/robot"
    earlier={}
    with sealed(robot/"scheduler.jsonl").open() as f:
        for ev in map(json.loads,f):
            if ev["event"]=="paired-input" and ev["step"]==index:
                raise ValueError("Paired schedules use their own budget")
            if ev["event"]=="receipt":
                if ev["call"]>=index:
                    raise ValueError("Receipt already resolved")
                earlier[ev["call"]]=ev
            if ev["event"]=="selection" and ev["step"]==index:
                break
        else:
            raise ValueError("Missing recorded choice")
    facts={}
    feedback=[]
    with sealed(robot/"model_calls.jsonl").open() as f:
        for i,line in enumerate(f,1):
            if i==index:
                cut=line.split(', "output":',1)[0].split(', "error":',1)[0]
                # Deliberately do not interpret an unfinished answer or its clock.
                dispatch=json.loads(cut+"}")
                break
            r=json.loads(line)
            accepted=set(earlier[i]["accepted"])
            data=r["input"]
            loc=data["geometry"]["station"]
            if loc in accepted and not data.get("pending_surveys") and not data.get("pending_recheck") and not data.get("pending_details"):
                if cfg["policy"].get("dispatch_clock"):
                    seconds=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
                    if earlier[i].get("feedback_s")!=seconds:
                        raise ValueError("Clock differs from the actual receipt")
                else:
                    seconds=earlier[i]["t"]-r["dispatched_monotonic_seconds"]+sum(r.get("preparation_seconds",{}).values())
                feedback.append((loc,seconds))
            for row in mobile.claims(r["output"]):
                for name,value in mobile.fields_in(row,earlier[i]["offer"]):
                    if name in accepted:
                        facts[name]=value
        else:
            raise ValueError("Missing dispatch")
    cutoff=dispatch["dispatched_monotonic_seconds"]
    poses={}
    elapsed=0.
    at="H"
    start=None
    with sealed(ep/"private/flight/flight.jsonl").open() as f:
        for action in map(json.loads,f):
            if action["t"]>cutoff:
                break
            if action["event"]=="start":
                poses=action["goals"]
                costs=mobile.Costs(poses,dict(history,leg_span=cfg["policy"].get("leg_span")))
            elif action["event"]=="move_start":
                start=start if start is not None else action["t"]
                leg=action["t"]
            elif action["event"]=="move_end":
                elapsed+=action["t"]-leg
                if action["key"] in poses:
                    costs.update(at,action["key"],action["t"]-start)
                    at=action["key"]
                    start=None
            elif action["event"]=="camera_end":
                photo=read(sealed(ep/"private/flight"/(action["name"]+".json")))
                costs.update(at,at,0.,photo=photo["received"]-photo["camera_begin"])
    costs.feedback=feedback
    s=mobile.State(tuple(earlier[index-1]["offer"]),facts,at,ev["age"],ev["unpaid_seconds"],
             cfg["per_arm"]-index,len(dispatch["image_sha256"]),cfg["motion_budget"]-elapsed,
             verified_finish=ev.get("preauthorized_finish",False))
    if s.work()!=ev["pending"] or s.at!=ev["at"] or dispatch["input"]["geometry"]["station"]!=at:
        raise ValueError("The known work does not reproduce")
    return cfg["policy"],s,costs,ev


def bench(ep,index,repeats):
    opts,s,c,recorded=replay(ep,index)
    cap=opts["compute_ms"]
    def run():
        c.cache.clear()
        c.read_cache.clear()
        return mobile.select(s,c,opts)
    profile=Profile()
    profile.runcall(run)
    stats=Stats(profile)
    attribution={}
    for code,entry in stats.stats.items():
        if code[2] in ("median","future","price","choose","histories","capacity"):
            attribution[code[2]]=dict(calls=entry[1],cumulative_ms=1000*entry[3])
    run()
    wall=[]
    cpu=[]
    votes=[]
    for _ in range(repeats):
        start=perf_counter()
        cpu0=process_time()
        out=run()
        cpu.append(1000*(process_time()-cpu0))
        wall.append(1000*(perf_counter()-start))
        votes.append(out["selected"])
    return dict(arm=ep.name,group=ep.parent.name,index=index,location=s.at,prior_photos=len(c.shots),
                recorded=dict(ms=1000*recorded["compute_s"],choice=recorded["selected"],why=recorded["why"],
                              values=recorded.get("scores",{})),
                measurements=dict(wall_ms=wall,cpu_ms=cpu,votes=votes,median_ms=median(wall),
                              p95_ms=percentile(wall,.95),overruns=sum(t>cap for t in wall)),
                recalculated=out.get("scores",{}),counters=attribution,
                note="Measured flight events and model callback clock approximations. No imputed performance.")


def scan(last,repeats):
    """Comparable effort on every sealed eligible decision, including failures."""
    rows=[]
    for n in range(1,last+1):
        root=BASE/("row-dev%02d"%n)
        for arm in ("without-merge","flexed"):
            ep=root/arm
            if not (ep/"digests.json").is_file():
                continue
            journal=lines(ep/"private/robot/scheduler.jsonl")
            pairs={e["step"] for e in journal if e["event"]=="paired-input"}
            for e in journal:
                if e["event"]!="selection" or e["step"] in pairs:
                    continue
                r=bench(ep,e["step"],repeats)
                r["prefix"]=digest(ep/"digests.json")
                rows.append(r)
    values=[t for r in rows for t in r["measurements"]["wall_ms"]]
    return dict(rows=rows,version=digest(Path(mobile.__file__)),program=digest(Path(__file__)),
                snapshots=len(rows),measurements=len(values),median_ms=median(values),
                p95_ms=percentile(values,.95),peak_ms=max(values),
                overruns=sum(r["measurements"]["overruns"] for r in rows))


def same_inputs(reference,candidate):
    def keys(group):
        return [(r["prefix"],r["group"],r["arm"],r["index"]) for r in group["rows"]]
    if not keys(candidate) or keys(reference)!=keys(candidate):
        raise ValueError("Different recorded prefix")
    matches=sum(a["recalculated"]==b["recalculated"] for a,b in zip(reference["rows"],candidate["rows"]))
    return dict(identical_scores=matches,changed_scores=candidate["snapshots"]-matches)


def main():
    ap=ArgumentParser()
    ap.add_argument("--group",default="row-dev07")
    ap.add_argument("--arm",default="flexed")
    ap.add_argument("--step",type=int,default=5)
    ap.add_argument("--repeats",type=int,default=60)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--through",type=int)
    ap.add_argument("--compare",type=Path)
    args=ap.parse_args()
    if args.through:
        result=scan(args.through,args.repeats)
        if args.compare:
            result.update(same_inputs(read(args.compare),result))
        write(args.out,result)
        print({k:v for k,v in result.items() if k not in ("rows","version","program")})
        return
    r=bench(BASE/args.group/args.arm,args.step,args.repeats)
    write(args.out,dict(r,program=digest(Path(__file__)),version=digest(Path(mobile.__file__))))
    print(r["recorded"]["choice"],r["recorded"]["why"],r["recorded"]["ms"],r["prior_photos"])
    print(r["counters"])
    print(r["measurements"]["median_ms"],r["measurements"]["p95_ms"],r["measurements"]["overruns"])
    print({k:round(v["gain_s"],4) for k,v in r["recalculated"].items()})


if __name__=="__main__":
    main()
