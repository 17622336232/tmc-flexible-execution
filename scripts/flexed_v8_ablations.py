"""Ablations under enumerated scenario weights, plus decision-only native replay."""
import argparse
from collections import Counter,defaultdict
from dataclasses import asdict
from itertools import product
from statistics import mean
from time import perf_counter,process_time
from pathlib import Path
import resource

from research.flexed_v8.evidence import inspect_contract,Ledger,Photo,heading,proposals,pending_mentions
from research.flexed_v8.experience import Sample,choose,windows,survival,Price
from research.flexed_v8.history import stats,digest
from research.flexed_v8.schedule import Route,Scenario,route_options,itinerary,metrics
from research.flexed_v8.room_policy import select,deferred_at_receipt
from research.flexed_v8.branches import Branch,Durations,simulate
from research.flexed_v8.referee import read,lines,where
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
            for i,(j,seen) in enumerate(zip(prior,traces)):
                output=j["output"]
                ledger.offers.update(proposals(output,contract))
                for row in output.get("records",[]):
                    if row.get("object_id") in seen["accepted"]:
                        ledger.facts[row["object_id"]]=row["facts"]["visible"]
                if i==0 and cfg["policy"].get("native_memory"):
                    ledger.offers.update(pending_mentions(contract,ledger.facts,output,seen["accepted"],seen["origin"]))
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
            methods=["common","proposal-off","without-early","without-defer","without-history","flexed"]
            if event.get("branch_order"):
                methods+=["optimistic-terminal","without-context"]
            for method in methods:
                settings={**cfg["policy"],"context_costs":False} if method=="without-context" else cfg["policy"]
                if method=="proposal-off":
                    isolated=Ledger(contract,event["epoch"])
                    isolated.photos.update(ledger.photos)
                    isolated.facts.update(ledger.facts)
                else:
                    isolated=ledger
                choice=select(isolated,event["location"],profile,costs,event["state"],settings,method)
                modes[method]=dict(decision=choice.get("branch_order",choice["selected"]),why=choice["why"],scores=choice["scores"])
            observed=event.get("branch_order",event["selected"])
            attempts.append(dict(observed=observed,alternatives=modes,
                               replay_matches=modes["flexed"]["decision"]==observed,
                               prior_calls=len(prior),proof=event["proof"],tail=event["tail"]))
        contrasts.append(dict(id=case["id"],eligible=bool(attempts),decisions=attempts))
    return contrasts


def branch_sensitivity(root,attempts):
    """Only after choices on frozen prefixes have been recorded, score every
    feasible *fixed* continuation under its observed gate and reply time.
    Re-evaluating executed actions later is excluded. The W/G/P alternatives
    have the same in-flight request, not a prediction of its unseen answer.
    Exposure and subsequent services use pre-decision costs or a fixed grid.
    """
    rows=[]
    for case in attempts:
        robot=root/case["id"]/"flexed/private/robot"
        events=lines(robot/"flex.jsonl")
        choices=[e for e in events if e["event"]=="decision" and e.get("tail")]
        for trial,event in zip(case.get("decisions",[]),choices):
            if event.get("branch_order") not in ("W","G","P") or event["state"].get("elapsed"):
                continue
            if not trial["replay_matches"]:
                raise ValueError("Factual start could not be replayed")
            prior=trial["prior_calls"]
            calls=lines(robot/"model_calls.jsonl")
            if len(calls)<=prior or "output" not in calls[prior]:
                continue
            incoming=calls[prior]
            br=Branch(**event["tail"]["branch"])
            prices=Durations(**event["prices"])
            handoff=next((e for e in events if e["event"]=="service-return" and e["t"]>event["t"]),None)
            gate=[r["facts"]["visible"] for r in incoming["output"].get("records",[])
                  if r.get("object_id")==br.trigger and type((r.get("facts") or {}).get("visible")) is bool]
            if not handoff or br.trigger not in handoff["accepted"] or len(gate)!=1:
                continue
            yes=gate[0] is br.wanted
            revealed="Y" if yes else "N"
            received=incoming["return_monotonic_seconds"]-incoming["dispatched_monotonic_seconds"]
            prices_grid={}
            for service in ("frozen",3.,6.,12.):
                for terminal in (False,True):
                    current=prices if service=="frozen" else Durations(**{**event["prices"],"service":service})
                    key=str(service)+("/reserve" if terminal else "/draft")
                    values={}
                    for m in "WGP":
                        if not trial["proof"].get(m,{}).get("admitted"):
                            continue
                        _,duration,_=simulate(br,m,revealed,received,current,reserve_terminal=terminal)
                        values[m]=duration
                    prices_grid[key]=dict(fixed_order_s=values,
                        selection_s={k:values.get(v["decision"]) for k,v in trial["alternatives"].items()})
            rows.append(dict(id=case["id"],event=event["branch_order"],owed=yes,
                observed_service_s=received,decision_support=event["samples"],estimates=prices_grid))
    if not rows:
        return None
    by_mode={}
    for k in rows[0]["estimates"]:
        arms=set.intersection(*(set(x["estimates"][k]["fixed_order_s"]) for x in rows))
        if not arms:
            continue
        means={a:mean(row["estimates"][k]["fixed_order_s"][a] for row in rows) for a in sorted(arms)}
        methods=set.intersection(*(set(x["estimates"][k]["selection_s"]) for x in rows))
        policy={m:mean(r["estimates"][k]["selection_s"][m] for r in rows)
            for m in sorted(methods) if all(r["estimates"][k]["selection_s"][m] is not None for r in rows)}
        by_mode[k]=dict(fixed=means,reselected=policy)
    return dict(scope="Analytical one-intervention suffix using the identical factual in-flight request. "
                "No fabricated subsequent answers, mission-level effect or closed-loop speed.",rows=rows,means=by_mode)


def proposal_at_receipt(root,*,native_probe=False):
    """Only the first normal reply and already available observations.
    No counterfactual model output is fabricated when no actual offer exists.
    """
    reg=read(root/"registration.json")
    cfg=reg["config"]
    if not cfg["policy"].get("mixed_at_receipt"):
        return []
    history=read(cfg["history"])
    if digest(Path(cfg["history"]))!=reg["files"][cfg["history"]]:
        raise ValueError("Changed timing profile")
    trials=[]
    for case in cfg["cases"]:
        for method in ("original","common","flexed"):
            ep=root/case["id"]/method
            if not (ep/"grade.json").exists():
                continue
            robot=ep/"private/robot"
            result=dict(id=case["id"],method=method)
            trials.append(result)
            first=next(iter(lines(robot/"model_calls.jsonl")),None)
            if not first or not first.get("output"):
                result.update(support="no-first-reply")
                continue
            task=first["input"]["authorized_task"]
            contract=inspect_contract(task)
            answer=first["output"]
            action=answer["action"]["type"]
            result.update(action=action,support="outside-contract")
            if not contract or task!=case["instruction"] or len(first["image_sha256"])!=1:
                continue
            name=first["input"]["current_image_id"]
            signature=digest(robot/(name+".jpg"))
            meta=read(robot/(name+".json"))
            if signature!=meta["sha256"] or signature!=first["image_sha256"][0]:
                raise ValueError("Bad source mapping")
            view=where(meta,read(ep/"result.json")["anchor"])
            frame=Photo(name,view,signature,meta["ros_stamp"],"archived")
            ledger=Ledger(contract,"archived")
            bound=ledger.bind([frame],first["dispatched_monotonic_seconds"],"archived")
            t=first["return_monotonic_seconds"]
            accepted=ledger.accept(bound,answer,t,"archived")
            if native_probe or cfg["policy"].get("native_memory"):
                mentioned=pending_mentions(contract,ledger.facts,answer,accepted,view)
                ledger.offers.update(mentioned)
                result["from_native_memory"]=len(mentioned)
            if not ledger.offers:
                result.update(support="no-confirmed-offer")
                continue
            if action!="record":
                result.update(support="retain-model-action")
                continue
            prices={"photo":[x["end"]-x["start"] for x in lines(robot/"physical.jsonl")
                        if x["kind"]=="photo" and x["ok"] and x["end"]<=t]}
            root_start=read(ep/"result.json")["started"]
            state=dict(images=1,elapsed=0.,remaining=cfg["deadline"]-(t-root_start),sends=cfg["per_arm"]-1)
            def attempt(source,history,mode="flexed"):
                a=deferred_at_receipt(source,view,answer,accepted,history,prices,state,cfg["policy"],mode,t)
                if a is None:
                    return None
                return dict(order=a["branch_order"],admitted=a["proof"].get("D",{}).get("admitted"),
                            scores=a["scores"],reference=a.get("against_reference"),reason=a["why"])
            selected=attempt(ledger,history)
            alternatives=dict(full=selected,missing_support=attempt(ledger,{**history,"joint_history":[],"receipt_workloads":[]}),
                              without_defer=attempt(ledger,history,"without-defer"))
            ledger.offers.clear()
            alternatives["proposal_off"]=attempt(ledger,history)
            result.update(support="reconstructed-first-reply",reselection=alternatives)
            event=next((e for e in lines(robot/"flex.jsonl") if e["event"]=="mixed-decision"),None)
            result["online_selection"]=event.get("branch_order") if event else None
            result["replay_matches"]=bool(event and selected and event["branch_order"]==selected["order"]) if event else None
    return trials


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


def phase_regression(path):
    """Controlled software regression with a closed historical profile.
    It is never used to change any prior decision, score or delivery.
    The synthetic proposal covers all fields to isolate the cost filter.
    """
    history=read(path)
    trials=[]
    for config in ("matched_01","competing","mirrored"):
        cfg=read("config/flexed_v8_"+config+".json")
        for case in cfg["cases"]:
            c=inspect_contract(case["instruction"])
            ledger=Ledger(c,"simulation")
            ledger.offers=set(c.work)
            ledger.facts={c.work[0].name:False}
            def decision(model,enabled=True,elapsed=0.,bound=False):
                current=ledger
                if bound:
                    # Simulate a successful *new* first return using the same
                    # proposal. No old outage is turned into an answer.
                    current=Ledger(c,"simulation")
                    first=c.work[0]
                    receipt=current.bind([Photo("image",first.view,"fixture",1.,"simulation")],2.,"simulation")
                    reply=dict(action=dict(type="record"),
                        work=[[w.name,w.view,*w.gate] for w in c.work],
                        records=[dict(object_id=first.name,facts=dict(visible=False),evidence_image_id="image")])
                    if current.accept(receipt,reply,3.,"simulation")!=[first.name]:
                        raise ValueError("Invalid simulated entry")
                state=dict(remaining=295-elapsed,images=2,sends=5,elapsed=elapsed)
                r=select(current,c.work[1].view,model,{},state,
                         dict(cfg["policy"],phase_support=enabled),"flexed")
                return dict(selected=r.get("branch_order",r["selected"]),reason=r["why"],
                            stress=r.get("entry_stress"),compute_ms=r["compute_ms"],scores=r["scores"],
                            exclusions={k:v["reason"] for k,v in r["proof"].items() if not v["admitted"]})
            def negative(**update):
                rows=[dict(x,**update) if not x["ok"] else x for x in history["medium"]]
                return decision({**history,"medium":rows},bound=True)
            results=dict(before=decision(history,False),after=decision(history),
                         compatible_timeout=negative(phase="continuation",n=2),
                         account=negative(status="rate_limit_exceeded"),
                         no_phase=negative(phase="unclassified"),
                         rejected=negative(status="metadata_refused"),unknown=negative(status="unresolved"),
                         long_wait=decision(history,elapsed=90.,bound=True),
                         with_fresh_bound_answer=decision(history,bound=True))
            trials.append(dict(task=config+"/"+case["id"],results=results))
    summary={}
    for label in trials[0]["results"]:
        summary[label]=dict(Counter(row["results"][label]["selected"] for row in trials))
    return dict(scope="Synthetic complete work proposals; software support check only",
        history=digest(path),statuses=dict(Counter(r.get("status") for r in history["medium"])),
        trials=trials,actions=summary)


def run(out,roots,phase_profile=None):
    report={"role":"offline mechanism and decision-level ablations only","new_model_requests":0,
            "controlled":controlled(),"invariance":sanity()}
    if phase_profile:
        report["post_development_regression"]=phase_regression(phase_profile)
        print("Support stress",report["post_development_regression"]["actions"])
    if roots:
        report["prefix_reselection"]={r.name:ablate_observed(r) for r in roots}
        report["receipt_reselection"]={r.name:proposal_at_receipt(r) for r in roots}
        # The ordinary-memory adapter postdates the original terminal study.
        # Probe only already-sealed first answers. Do not substitute this
        # later policy's decisions for the interventions actually dispatched.
        report["projected_original_first_receipts"]={
            r.name:[v for v in proposal_at_receipt(r,native_probe=True) if v["method"]=="original"]
            for r in roots if read(r/"registration.json")["config"].get("policy",{}).get("final_pair")}
        report["branch_sensitivity"]={r.name:branch_sensitivity(r,report["prefix_reselection"][r.name]) for r in roots}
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
    a.add_argument("--phase-profile",type=Path)
    args=a.parse_args()
    run(args.out,args.roots,args.phase_profile)
