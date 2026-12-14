"""Analyze the predeclared mobile engineering changes without resending any request."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean,median
from time import perf_counter,process_time
from research.flexed_v8.history import digest,percentile
from research.flexed_v8.mobile import Costs,State,select,proposal,histories
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_mechanism import clocks,study,ROOT,CFG


def rebuild_proposals(folder):
    """Only inspect what was returned, without a fresh answer for changed evidence."""
    result=[]
    cfg=read(folder/"registration.json")["config"]
    sites=tuple("S"+str(i+1) for i in range(cfg["count"]))
    for method in ("prefetch","flexed"):
        ep=folder/method
        robot=ep/"private/robot"
        logs=lines(robot/"scheduler.jsonl")
        dispatch=lines(robot/"model_calls.jsonl")
        receipts={r["call"]:r for r in logs if r["event"]=="receipt"}
        executed=read(ep/"grade.json")
        released=set()
        detailed=[]
        retained=[]
        for i,call in enumerate(dispatch,1):
            reply=call["output"]
            if reply.get("work"):
                before=tuple(receipts[i]["offer"])
                after=proposal(reply["work"],sites,released)
                if after!=before:
                    detailed.append(dict(step=i,before=before,after=after,previously_released=sorted(released)))
            for r in reply.get("records",[]):
                if r["object_id"] in receipts[i]["accepted"] and r["facts"].get("cracked") is True:
                    released.add("D"+r["object_id"][1:])
            if reply.get("action",{}).get("type")!="record":
                continue
            held=next((r for r in logs if r["event"]=="defer-exposure" and r["name"]=="onboard_lag%04d"%i),None)
            if not held or i==len(dispatch):
                continue
            first=read(robot/(held["name"]+".json"))
            current=read(robot/(dispatch[i]["input"]["current_image_id"]+".json"))
            if (current["key"]==first["key"] and current["epoch"]==first["epoch"] and
                    first["received"]<=call["return_monotonic_seconds"]<current["received"]):
                retained.append(dict(step=i,site=first["key"],same_epoch=True,exposures=[first["exposure"],current["exposure"]],
                    extra_photo_seconds=current["received"]-current["camera_begin"],
                    delivered_later_exposure=executed["evidence"].get(current["key"],{}).get("exposure")==current["exposure"]))
        result.append(dict(method=method,proposals=detailed,duplicate_record_captures=retained))
    return result


def stages():
    h,c=clocks()
    cfg=read(CFG)
    # One change at a time, holding both hypothetical labels and clocks fixed.
    results=[]
    def run(name,profile,costs):
        result=study(cfg,profile,costs)
        pairs=result["table"]["without-history"]
        rows=result["rows"]
        variants=[r for r in rows if r["method"]=="flexed"]
        fixed=[r for r in rows if r["method"]=="without-history"]
        results.append(dict(name=name,full=result["table"]["flexed"],fixed=pairs,
             min_gain=min(b["restricted"]-a["restricted"] for a,b in zip(variants,fixed)),
             max_gain=max(b["restricted"]-a["restricted"] for a,b in zip(variants,fixed)),
             active=dict(Counter(choice for a in variants for choice in a["decisions"]))))
    run("initial",h,c)
    for opt in ("fractional_mass","suffix_consistent","overlap_known","observed_speed"):
        cfg["policy"][opt]=True
        run(opt,h,c)
    profile=read(ROOT/"row-history-02.json")
    run("new-clock-support-separate",profile,Costs(c.goals,profile))
    return results


def frozen_states():
    """The stage, current observations and attachment count are fixed before each decision."""
    h,c=clocks()
    cfg=read("config/flexed_v8_mobile_03.json")
    costs=Costs(c.goals,read(cfg["history"]))
    o=("S1","S2","S3")
    return costs,cfg["policy"],[
        State(o,{},"S1",.01,528.,8,2,150.),
        State(o,{"S1":True},"S2",.01,510.,7,3,142.),
        State(o,{"S1":True,"S2":False},"S3",.01,494.,5,4,140.),
        State(o,{"S1":True,"S2":True},"S3",.01,494.,5,4,140.),
        State(o,{"S1":True,"S2":True,"S3":False},"D2",.01,470.,4,4,130.)]


def measure(n):
    costs,opts,states=frozen_states()
    t=perf_counter()
    cpu=process_time()
    samples=[]
    regimes=Counter()
    for i in range(n):
        state=states[i%len(states)]
        begin=perf_counter()
        r=select(state,costs,opts)
        regimes[(state.at,r["why"],r["selected"])]+=1
        samples.append(1000*(perf_counter()-begin))
    return dict(calls=n,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
        avg_ms=mean(samples),med_ms=median(samples),p95_ms=percentile(samples,.95),
        p99_ms=percentile(samples,.99),over_limit=sum(v>opts["compute_ms"] for v in samples),
        choices=[dict(at=k[0],reason=k[1],choice=k[2],n=v) for k,v in sorted(regimes.items())])


def main():
    parser=ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--compute",type=int,default=150)
    args=parser.parse_args()
    if args.compute<5:
        raise ValueError("Include each of the five distinct real-time decision states")
    d=dict(prior_version="436807f",protocol=digest(Path("config/flexed_v8_mobile_03.json")),
           policy=digest(Path("research/flexed_v8/mobile.py")),code=digest(Path(__file__)),
           evidence=rebuild_proposals(ROOT/"row-dev02"),steps=stages(),compute=measure(args.compute),
           scope="No additional sends. Changed image sets have no imputed semantic outcomes. Zero efficacy claims from mechanism tests.")
    write(args.out,d)
    print(d["evidence"])
    for q in d["steps"]:
        print(q["name"],round(q["full"]["mean_cost"],4),round(q["fixed"]["mean_cost"],4),q["fixed"]["flexed_win_tie_loss"])
    print(d["compute"])


if __name__=="__main__":
    main()
