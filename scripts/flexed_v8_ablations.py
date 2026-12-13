"""Ablations under enumerated scenario weights, plus decision-only native replay."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
from itertools import product
from statistics import mean
from time import perf_counter,process_time
from pathlib import Path
import resource

from research.flexed_v8.evidence import inspect_contract,Ledger,Photo,heading,proposals
from research.flexed_v8.experience import Sample,choose,windows,survival,Price
from research.flexed_v8.history import stats,digest
from research.flexed_v8.schedule import Route,Scenario,route_options,itinerary,metrics
from research.flexed_v8.room_policy import select
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write,distribution,price_route


def controlled():
    """Appendix B extension. Same information, deadlines, and overhead charge for all.

    Compare against a fixed preference ordering which never uses a task's
    true outcome. Enumerate possible returned answers even if their estimated
    mass is zero. A separate count tests feasibility on shared service cases.
    """
    result=[]
    for positive,early,horizon in product((.05,.60),(False,True),(21.,30.)):
        q=Route(allow_early=early,horizon=horizon)
        history=list(distribution(positive))
        prices=price_route(q)
        opts=route_options(route=q)
        legal=[m for m in "WGP" if opts[m]["admitted"]]
        observations={}
        for mode in legal:
            trials=[(s.weight,itinerary(mode,Scenario(s.duration,*s.outcome),q)) for s in history]
            observations[mode]={"seconds":sum(w*t.cost for w,t in trials),
                                "success":1-sum(w*t.fail for w,t in trials),
                                "wait":sum(w*metrics(t.spans)["wait_s"] for w,t in trials),
                                "calls":sum(w*metrics(t.spans)["calls"] for w,t in trials)}
        group={"example":history}
        def best(names):
            return choose("W",names,group,prices,margin=.1,max_risk=0.)["selected"]
        modes={"full":best(legal),"without-early":best([k for k in legal if k!="P"]),
               "without-defer":best([k for k in legal if k!="G"]),
               "fixed-wait":"W","fixed-leave":next(k for k in "GPW" if k in legal),
               "fixed-capture":next(k for k in "PGW" if k in legal)}
        # Independent exact decision on the same feasible set, not a surrogate
        # slower search. Ties should be reported even if the study needs contrast.
        modes["same-information-enumeration"]=min(legal,key=lambda k:observations[k]["seconds"])
        result.append(dict(positive=positive,early=early,horizon=horizon,legal=legal,
                           actions=modes,prices=observations))
    means={m:{k:mean(row["prices"][row["actions"][m]][k] for row in result)
              for k in ("seconds","success","wait","calls")} for m in result[0]["actions"]}
    return {"domain":"Illustrative model, time starts at first pending request, not online speed",
            "rows":result,"equal_weight":means,
            "full_vs_exact_ties":sum(r["actions"]["full"]==r["actions"]["same-information-enumeration"] for r in result)}


def ablate_observed(root):
    """Use only the prefix preceding each actual decision, no label or future cost."""
    reg=read(root/"registration.json")
    cfg=reg["config"]
    profile=read(cfg["history"])
    contrasts=[]
    for case in cfg["cases"]:
        ep=root/case["id"]/"flexed"
        if not (ep/"grade.json").exists():
            continue
        robot=ep/"private/robot"
        replies=lines(robot/"model_calls.jsonl")
        events=lines(robot/"flex.jsonl")
        photos=lines(robot/"physical.jsonl")
        attempts=[]
        contract=inspect_contract(case["instruction"])
        if contract is None:
            contrasts.append(dict(id=case["id"],eligible=False,why="outside bounded validator"))
            continue
        for event in events:
            if event["event"]!="decision" or not event.get("tail"):
                continue
            now=event["t"]
            prior=[j for j in replies if j.get("return_monotonic_seconds",float("inf"))<now]
            traces=[e for e in events if e["event"]=="service-return" and e["t"]<now]
            if len(prior)!=len(traces):
                raise ValueError("Prior service history mismatch")
            ledger=Ledger(contract,event["epoch"])
            for j,seen in zip(prior,traces):
                output=j["output"]
                ledger.offers.update(proposals(output,contract))
                for row in output.get("records",[]):
                    if row.get("object_id") in seen["accepted"]:
                        ledger.facts[row["object_id"]]=row["facts"]["visible"]
            if sorted(ledger.facts)!=event["available"] or sorted(r.name for r in ledger.offers)!=event["offered"]:
                raise ValueError("Could not reconstruct the contemporaneous proposal")
            # Recreate only the observation history already acquired by the
            # decision time. Later pictures and labels cannot select a cost stratum.
            archive=sorted(robot.glob("onboard_????.json"))
            origin=read(archive[0])["yaw"]
            for path in archive:
                meta=read(path)
                if meta["ros_stamp"]>now:
                    continue
                if digest(path.with_suffix(".jpg"))!=meta["sha256"]:
                    raise ValueError("Unbound photo in replay")
                ledger.photos[path.stem]=Photo(path.stem,heading(meta["yaw"],origin),meta["sha256"],
                                               meta["ros_stamp"],event["epoch"])
            costs=defaultdict(list)
            for action in photos:
                if action["end"]<now and action["kind"]=="photo" and action["ok"]:
                    costs["photo"].append(action["end"]-action["start"])
            modes={}
            methods=["common","without-early","without-defer","without-history","flexed"]
            if event.get("branch_order"):
                methods+=["optimistic-terminal","without-context"]
            for method in methods:
                settings={**cfg["policy"],"context_costs":False} if method=="without-context" else cfg["policy"]
                choice=select(ledger,event["location"],profile,costs,event["state"],settings,method)
                modes[method]=dict(decision=choice.get("branch_order",choice["selected"]),why=choice["why"],scores=choice["scores"])
            observed=event.get("branch_order",event["selected"])
            attempts.append(dict(observed=observed,alternatives=modes,
                               replay_matches=modes["flexed"]["decision"]==observed,
                               prior_calls=len(prior),proof=event["proof"],tail=event["tail"]))
        contrasts.append(dict(id=case["id"],eligible=bool(attempts),decisions=attempts))
    return contrasts


def service_sensitivity(profile,opts):
    """Synthetic latency perturbation using *the same* frozen physical measurements.

    No held-out answer is an input. Check unsupported tails and how motion cost
    shifts preference between serial, aggregation and a concurrent acquisition.
    """
    cfg=read("config/flexed_v8_matched_01.json")
    c=inspect_contract(cfg["cases"][0]["instruction"])
    l=Ledger(c,"sim")
    l.offers=set(c.work)
    l.facts={c.work[0].name:False}
    result=[]
    for elapsed,move_s in product((0.,5.,20.),(.2,4.2,8.)):
        h={**profile,"motions":{**profile["motions"],"左侧右侧":[move_s]}}
        state=dict(remaining=280,sends=5,images=2,elapsed=elapsed)
        v=select(l,"左侧",h,{},state,opts)
        result.append(dict(assumed_elapsed=elapsed,assumed_travel=move_s,
                      selected=v["selected"],why=v["why"],scores=v["scores"]))
    return result


def sanity():
    # Before a result is visible, the set of candidates and dispatch must
    # stay unchanged under interventions on all unobserved downstream returns.
    simultaneous=[]
    for outcome,result in [("negative",""),("positive",""),("unknown","positive"),("unknown","negative")]:
        t=itinerary("G",Scenario(10,outcome,result))
        simultaneous.append([(start,k,n) for start,end,k,n in t.spans if start<10])
    return dict(unique_histories=len({str(x) for x in simultaneous}),dispatch_before_reply=simultaneous[0])


def run(out,roots):
    report={"role":"offline mechanism and decision-level ablations only","new_model_requests":0,
            "controlled":controlled(),"invariance":sanity()}
    if roots:
        report["prefix_reselection"]={r.name:ablate_observed(r) for r in roots}
        cfg=read(roots[-1]/"registration.json")["config"]
        profile=read(cfg["history"])
        report["cost_perturbations"]=service_sensitivity(profile,cfg["policy"])
    write(out,report)
    print(report["controlled"]["equal_weight"])
    for key,group in report.get("prefix_reselection",{}).items():
        print(key,[(r["id"],[[(m,v["decision"]) for m,v in d["alternatives"].items()] for d in r.get("decisions",[])]) for r in group])
    print([(r["assumed_elapsed"],r["assumed_travel"],r["selected"]) for r in report.get("cost_perturbations",[])])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("roots",type=Path,nargs="*")
    args=a.parse_args()
    run(args.out,args.roots)
