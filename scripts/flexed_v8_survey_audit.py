"""Causal prefix replay of the three previously rejected, ordinary survey steps.

The replay checks each recorded prefix separately. It never issues an
action, creates an alternate successful mission or charges an observed
service duration to the decision which precedes that duration.
"""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.choice import permission
from research.flexed_v8.history import digest
from research.flexed_v8.inbound import capacity
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Costs,Ledger,State,resolve_station,select
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data
from scripts.flexed_v8_row import public_controls


SOURCE=BASE/"row-cross08"
DEST=BASE/"survey-offline-01"


def inspect(s,prices,opt):
    """Inputs limited to the established offer, current robot and past clocks."""
    target=next(k for k in s.work() if k!=s.at)
    fixed=dict(opt,single_pass_camera=True)
    old=select(s,prices,opt,can_defer=False)
    changed=select(s,prices,fixed,can_defer=False)
    if old["why"]!="joint-inconsistent-collective" or old["selected"]!="wait":
        raise ValueError("Source decision no longer reproducible")
    bad={}
    for name,task in (("one_slot",replace(s,sends=1)),("tight_clock",replace(s,remaining=5.)),
                      ("short_motion",replace(s,motion_left=3.)),("camera_closed",replace(s,shutter=False)),
                      ("missing_suffix",replace(s,collective_tails=())),
                      ("unresolved_rank",replace(s,collective_tails=((),(s.at,))))):
        bad[name]=capacity(task,target,fixed)["ok"]
    if any(bad.values()):
        raise ValueError("Granted unsupported work")
    return dict(at=s.at,open=s.work(),prior_receipts=len(prices.feedback),before=old["why"],
                selected=changed["selected"],after=changed["why"],target=target,
                proof=changed["proof"],invalid_controls_admitted=bad)


def project():
    cfg=read(SOURCE/"registration.json")["config"]
    options=public_controls(cfg)
    schema=options["inspection"]
    if not options["explicit_choice"] or not schema.survey_only:
        raise ValueError("Require a publicly one-pass instrument")
    folder=SOURCE/"flexed"
    first=lines(folder/"private/flight/flight.jsonl")[0]
    robot=folder/"private/robot"
    goals=first["goals"]
    sites=tuple(k for k in goals if k.startswith("S"))
    book=Ledger(sites,first["epoch"],schema=schema)
    intent=Intention()
    history=read(cfg["history"])
    if digest(Path(cfg["history"]))!=read(SOURCE/"registration.json")["files"][cfg["history"]]:
        raise ValueError("Different frozen clocks")
    prices=Costs(goals,dict(history,leg_span=cfg["policy"]["leg_span"]))
    calls=lines(robot/"model_calls.jsonl")
    actions=lines(robot/"scheduler.jsonl")
    jobs,body,opening=clock_data(folder)
    plan=[]
    cursor=0
    previous="H"
    spent=0.
    for n,call in enumerate(calls,1):
        data=call["input"]
        current=data["geometry"]["station"]
        at=call["dispatched_monotonic_seconds"]
        if any(x.startswith("D") for x in data["scene_conditions"]["service_poses"]):
            raise ValueError("Unexpected secondary site")
        while cursor<len(body) and body[cursor][1]<=at:
            a,b,what,key=body[cursor]
            cursor+=1
            if what=="move":
                prices.update(previous,key,b-a)
                previous=key
                spent+=b-a
            else:
                record=read(robot/(data["current_image_id"]+".json"))
                if record["key"]!=key or record["received"]>at:
                    raise ValueError("Future photo")
                prices.update(key,key,0.,photo=record["received"]-record["camera_begin"])
        if previous!=current:
            raise ValueError("Wrong starting station")
        targets=[k for k in intent.order if k not in book.facts and k!=current]
        if targets:
            trace,=[e for e in actions if e["event"]=="selection" and e["step"]==n]
            if (trace["at"]!=current or trace["why"]!="joint-inconsistent-collective"
                    or trace["age"]<0 or not intent.on_finish or not intent.on_survey):
                raise ValueError("Not the recorded eligibility failure")
            s=State(intent.order,dict(book.facts),current,trace["age"],trace["unpaid_seconds"],
                    cfg["per_arm"]-n,len(call["image_sha256"]),cfg["motion_budget"]-spent,
                    verified_finish=intent.on_finish,collective_tails=book.continuations())
            result=inspect(s,prices,cfg["policy"])
            plan.append(dict(call=n,**result))
        # Return the original reply only *after* pricing this decision.
        frames={k:read(robot/(k+".json")) for k in shown_ids(data)}
        answer=call["output"]
        received=call["return_monotonic_seconds"]
        added=book.accept(answer,frames,received)
        act=answer.get("action") or {}
        intent=permission(answer,sites,resolve_station(act.get("goal"),goals),intent,
                          book.facts,book.conflict or book.violations,first=n==1)
        book.offer=intent.order
        if current in added:
            prices.feedback.append((current,received-at))
    if opening or len(plan)!=3 or not book.permits("H"):
        raise ValueError("Incomplete transfer prefix")
    # Only in the post-hoc assessment may actual future actions, grades,
    # evidence links and request durations enter the timing sensitivity.
    before=audit(folder,cfg)
    grade=read(folder/"grade.json")
    if not before["passed"] or before["overlap_s"] or before["adopted"]:
        raise ValueError("Expected an entirely sequential source")
    saved=0.
    for item in plan:
        n=item["call"]
        next_step=jobs[n][0]
        start,stop=jobs[n-1][:2]
        local=[(b-a,k,site) for a,b,k,site in body if stop<=a<b<=next_step]
        if ([(k,v) for _,k,v in local]!=[("move",item["target"]),("photo",item["target"])]
                or grade["evidence"][item["target"]]["call"]!=n+1):
            raise ValueError("Cannot transport the original action")
        ceiling=min(stop-start,sum(dt for dt,_,_ in local))
        item["posthoc_ceiling_s"]=ceiling
        if item["selected"]=="advance-survey":
            saved+=ceiling
    return dict(source=digest(folder/"digests.json"),measured_s=before["elapsed_s"],
                steps=plan,credit_ceiling_s=saved,conditional_floor_s=before["elapsed_s"]-saved,
                scope="Fixed old prefixes, not three executed moves or a new online duration.")


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("run","verify"))
    mode=ap.parse_args().mode
    results=project()
    if mode=="run":
        DEST.mkdir()
        write(DEST/"prefix.json",results)
    elif results!=read(DEST/"prefix.json"):
        raise ValueError("Reproduction failed")
    print([(t["at"],t["after"],t["selected"]) for t in results["steps"]])
    print(results["credit_ceiling_s"],results["conditional_floor_s"])
