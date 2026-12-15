"""Which original search decisions survive uncertainty about GPT's first choice?

Use only the prior work offer, live attachment metadata, timing of actions
already finished, and a frozen history. The receipts under consideration
are deliberately withheld until the decisions are fixed. No online access.
"""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.choice import permission
from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Costs,State,resolve_station,select
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data


def first_state(cfg,goals,reply,prior,images,age,remaining,position,width,completed_move):
    """Nothing after dispatch and no task label, selection or true identity."""
    sites=tuple(k for k in goals if k.startswith("S"))
    action=reply["action"]
    grant=permission(reply,sites,resolve_station(action.get("goal"),goals),Intention(),{},False,first=True)
    if (not grant.on_finish or grant.order[0]!=position or reply.get("records") or not images
            or completed_move<=0 or not 0<=age<cfg["per_request"]):
        raise ValueError("Not a comparable named-search commitment")
    options=dict(cfg["policy"],single_pass_camera=True,single_target=True)
    prices=Costs(goals,dict(prior,leg_span=options["leg_span"]))
    prices.update("H",position,completed_move)
    for key,t in images:
        if not 0<t<=options["photo_bound"]:
            raise ValueError("Invalid exposure time")
        prices.update(key,key,0.,photo=t)
    s=State(grant.order,{},position,age,remaining,cfg["per_arm"]-2,width,
            cfg["motion_budget"]-completed_move,verified_finish=grant.on_finish,collective_tails=((),))
    return s,prices,options


def reconstruct(group):
    root=BASE/group
    f=root/"flexed"
    reg=read(root/"registration.json")
    cfg=reg["config"]
    if (cfg["id"]!=group or cfg["transfer"].get("scope")!="one" or cfg["study"]!="development"
            or digest(Path(cfg["history"]))!=reg["files"][cfg["history"]]):
        raise ValueError("Different frozen inputs")
    r=f/"private/robot"
    first,second=lines(r/"model_calls.jsonl")[:2]
    issued=second["dispatched_monotonic_seconds"]
    survey=second["input"]
    if first["return_monotonic_seconds"]>=issued or first["input"]["geometry"]["station"]!="H":
        raise ValueError("Preceding commitment unavailable")
    entry,=[e for e in lines(r/"scheduler.jsonl") if e["event"]=="selection" and e["step"]==2]
    goals=lines(f/"private/flight/flight.jsonl")[0]["goals"]
    at=survey["geometry"]["station"]
    ids=shown_ids(survey)
    frames=[]
    if len(ids)!=2 or len(set(ids))!=2 or len(second["image_sha256"])!=2:
        raise ValueError("Not a single fresh camera reading")
    for name,h in zip(ids,second["image_sha256"]):
        if not name.startswith("onboard_") or not name[8:].isalnum():
            raise ValueError("Invalid image")
        meta=read(r/(name+".json"))
        if meta["received"]>issued or digest(r/(name+".jpg"))!=h or h!=meta["sha256"]:
            raise ValueError("Invalid or future image")
        frames.append((meta["key"],meta["received"]-meta["camera_begin"]))
    jobs,body,_=clock_data(f)
    leg,=[q for q in body if q[2]=="move" and q[1]<issued]
    if leg[3]!=at or [k for k,t in frames]!=["H",at]:
        raise ValueError("Inconsistent first arrival")
    state,costs,opt=first_state(cfg,goals,first["output"],read(cfg["history"]),frames,entry["age"],
                       entry["unpaid_seconds"],at,len(ids),leg[1]-leg[0])
    original=select(state,costs,opt,can_defer=False)
    candidate=select(state,costs,dict(opt,unknown_position=True),can_defer=False)
    if (original["selected"]!=entry["selected"] or original["target"]!=entry["target"]
            or original["proof"]!=candidate["proof"]
            or any(not isclose(original[k],entry[k],abs_tol=.001) for k in
                   ("home_here_s","home_after_s","next_approach_s","shutter_s"))
            or not isclose(original["scores"]["advance-survey"]["gain_s"],
                           entry["scores"]["advance-survey"]["gain_s"],abs_tol=.001)):
        raise ValueError("Historical decision not reproduced")
    # The two decisions are now fixed. Only now verify the actual trajectory.
    result=audit(f,cfg)
    _,_,method,job=jobs[1]
    if method!="model" or job!=2 or jobs[1][0]!=issued:
        raise ValueError("Timing mismatch")
    goal=resolve_station(second["output"]["action"].get("goal"),goals)
    moved=[(a,b,k,v) for a,b,k,v in body if issued<=a<jobs[1][1]]
    estimate=dict(group=group,source=digest(f/"digests.json"),at=at,next=entry["target"],
        registered=original["selected"],registered_gain_s=original["scores"]["advance-survey"]["gain_s"],
        uncertain=candidate["selected"],gain_by_outcome_s={
            k:v["gain_s"] for k,v in candidate["endpoint_scores"].items()},
        forecast_home_change_s=original["home_after_s"]-original["home_here_s"],
        observed_reply_to=goal,actual_passed=result["passed"],
        observed_pending_body_s=sum(b-a for a,b,k,v in moved),
        observed_overlap_s=sum(min(b,jobs[1][1])-a for a,b,k,v in moved))
    if goal=="H":
        estimate["observed_case"]="requested-home"
    elif goal==entry["target"]:
        estimate["observed_case"]="same-next"
    else:
        estimate["observed_case"]="different-request"
    return estimate


def measure():
    return dict(rows=[reconstruct("row-cross%02d"%n) for n in (10,12,13)],sends=0,
                scope="First outstanding camera request only. Costs are projected, no alternative whole-task score.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("save","verify"))
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    data=measure()
    if args.mode=="save":
        write(args.out,data)
    elif data!=read(args.out):
        raise ValueError("Historical estimate changed")
    for q in data["rows"]:
        print(q["group"],q["registered"],q["uncertain"],q["gain_by_outcome_s"],q["observed_case"])
