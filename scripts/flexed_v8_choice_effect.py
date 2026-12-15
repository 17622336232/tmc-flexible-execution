"""Separate what the programs proposed from where their time went.

Read only sealed development records. The phase between first exposure
and the verified return isolates the decision to hold vs. issue across
matching complete itineraries. This is retrospective, never policy input.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median,mean
from math import isfinite
from collections import Counter

from research.flexed_v8.referee import lines,read
from research.flexed_v8.history import digest
from scripts.flexed_v8_cohort_report import material_credit
from scripts.flexed_v8_plan_origin import OLD,inspect,PAPERS
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data,overlap_at
from scripts.flexed_v8_diagnostics import write

ORDINARY=tuple(n for n in (*OLD,*range(20,28)) if n!=11)
ARMS=("flexed",*PAPERS)


def each_time(legs,durations):
    """Best immediate departure after issue. No further action after last site."""
    if (not legs or len(legs)+1!=len(durations)
            or any(type(t) not in (int,float) or not isfinite(t) or t<=0 for t in (*legs,*durations))):
        raise ValueError("Incomplete leg or service")
    return sum(max(a,b) for a,b in zip(legs,durations))+durations[-1]


def threshold(legs,durations,spares=0.):
    """Price of a group read that ties the singly issued schedule."""
    if not isfinite(spares) or spares<0:
        raise ValueError("Unpriced spare shutter")
    return each_time(legs,durations)-sum(legs)-spares


def isolate(folder,cfg,summary):
    """Admit only the same four-front program without repairs or delays."""
    stats=audit(folder,cfg)
    method=folder.name
    robot=folder/"private/robot"
    calls=lines(robot/"model_calls.jsonl")
    jobs,body,interrupted=clock_data(folder)
    grade=read(folder/"grade.json")
    if interrupted or not stats["passed"] or stats["required"]!=4 or len(jobs)!=len(calls):
        return None
    steps=body[1:9]
    order=[v[3] for v in steps[::2]]
    if (body[0][2:]!=("photo","H") or len(body)<10 or len(order)!=4 or set(order)!=set(grade["evidence"])
            or [v[2:] for v in steps]!=[(a,k) for k in order for a in ("move","photo")]
            or body[-1][2:]!=("move","H") or any(v[2]!="move" or not v[3].startswith("home-leg-") for v in body[9:-1])):
        return None
    a,b,c,d=jobs[0]
    start=body[2][1]
    home=body[9][0]
    if b>start or jobs[1][0]<start or jobs[-1][1]>home:
        return None
    for j,key in enumerate(order):
        v=grade["evidence"][key]
        frame=read(robot/(v["source"]+".json"))
        if (v["camera"]!=body[2+2*j][0] or frame["exposure"]!=v["exposure"]
                or frame["key"]!=key or frame["sha256"]!=digest(robot/(v["source"]+".jpg"))):
            return None
    # Use only the jointly shared required work. Either one complete camera
    # turn or four one-site turns. Never infer an answer to an unasked probe.
    ready=[]
    for i,q in enumerate(calls[1:],2):
        views=q["input"].get("question_photos",[])
        if (not views or any(r["view"] not in grade["evidence"]
                or grade["evidence"][r["view"]]["source"]!=r["image_id"]
                or grade["evidence"][r["view"]]["call"]!=i for r in views)):
            return None
        ready.append(tuple(r["view"] for r in views))
    if method=="flexed":
        if (ready!=[(k,) for k in order] or not summary["group_permitted"] or not summary["verified"]
                or not summary["decision"].get("proof",{}).get("ok")):
            return None
        proof=material_credit(folder,cfg)
        if len(proof)!=3 or any(not v["same_destination"] or v["accepted_on"]!=v["used_on"] for v in proof):
            return None
    elif ready!=[tuple(order)] or not summary["authored"]["whole"] or not summary["adopted"]:
        return None
    covered=overlap_at(jobs[1:],body,method)
    durations=[b-a for a,b,_,_ in jobs[1:]]
    legs=[sum(y-x for x,y,_,_ in body[j:j+2]) for j in (3,5,7)]
    rest=home-start-sum(legs)-sum(durations)+covered
    if rest<-.0001:
        raise ValueError("Phase does not reconcile")
    if method=="flexed" and abs(covered-sum(x["covered_s"] for x in proof))>.0001:
        raise ValueError("Unattributed advance")
    pref="whole"
    if method=="flexed":
        pref=summary.get("basis") or summary.get("reader")
        if pref not in ("each","together"):
            pref="unspecified"
    return dict(order=order,legs=legs,seconds=durations,until_first_s=start-read(folder/"result.json")["started"],
                phase_s=home-start,flight_and_camera_s=sum(legs),net_wait_s=sum(durations)-covered,
                exposed_other_s=rest,overlap_s=covered,total_s=stats["elapsed_s"],
                finish_s=stats["elapsed_s"]-(home-read(folder/"result.json")["started"]),
                first_plan=pref)


def trial(n):
    outcome=inspect(n)
    group=outcome["group"]
    root=BASE/group
    cfg=read(root/"registration.json")["config"]
    campaigns=outcome["arms"]
    row=dict(group=group,scope=outcome["scope"],
             failures=[m for m in (*ARMS,"original") if not campaigns[m]["passed"]])
    if outcome["scope"]!="all":
        return dict(row,reason="conditional-or-search")
    if set(row["failures"])&set(ARMS):
        return dict(row,reason="comparison-arm-failure")
    parts={m:isolate(root/m,cfg,campaigns[m]) for m in ARMS}
    if not all(parts.values()):
        return dict(row,reason="different-or-incomplete-question-pattern",
                    excluded=[m for m,t in parts.items() if not t])
    first=parts["flexed"]
    if any(arm["order"]!=first["order"] for arm in parts.values()):
        return dict(row,reason="different-order")
    decision=campaigns["flexed"]["decision"]
    # Use only previously measured shutter costs for the three protective
    # backup shots a FlexED whole plan would pay. Baselines pay their real
    # costs, without adding synthetic work. Never score a missing alternate.
    from scripts.flexed_v8_permission_transfer import prelude
    _,prefix=prelude(n)
    if not prefix:
        raise ValueError("Unknown predecision state")
    shutter=median(prefix[3].shots)
    log=lines(root/"flexed/private/robot/scheduler.jsonl")
    entry,=[v["decision"] for v in log if v["event"]=="whole-declined" and v["step"]==2]
    cutoff=entry["latest_profitable_group_s"]
    if abs(cutoff-(decision["single_reference_s"]-decision["motion_and_spares_s"]
                   -cfg["policy"]["compute_ms"]/1000-cfg["policy"]["margin"]))>.00001:
        raise ValueError("Wrong decision threshold")
    t=threshold(first["legs"],first["seconds"])
    peers={}
    for m in PAPERS:
        paper=parts[m]
        # With each job assigned a six-second clock this only diagnoses
        # the itinerary. Keep the actually executed arms separate.
        service,=paper["seconds"]
        delta={k:first[k]-paper[k] for k in ("until_first_s","phase_s","finish_s","total_s")}
        if abs(delta["total_s"]-sum(delta[k] for k in ("until_first_s","phase_s","finish_s")))>.00001:
            raise ValueError("Unreconciled completion difference")
        peers[m]=dict(measured=delta,first_fixed_delta_s=delta["total_s"]-delta["until_first_s"],
            equal_leg_group_minus_each_s=service-t,with_reserve_group_minus_each_s=service-t+3*shutter,
            fixed_6_group_minus_each_s=6.-threshold(first["legs"],[6.]*4,3*shutter))
    return dict(row,reason="matched-operations",data=parts,
               group_break_even_without_spares_s=t,with_three_spares_s=t-3*shutter,
               predicted_group_limit_s=cutoff,
               original_pricing=decision["why"],peers=peers)


def summarize(items):
    used=[v for v in items if v["reason"]=="matched-operations"]
    if len({v["group"] for v in items})!=len(items):
        raise ValueError("Repeated observation")
    return dict(dispatches=0,rows=items,reasons=dict(Counter(v["reason"] for v in items)),
                matched=len(used),scope="Diagnostic with different real photos. Alternate costs are not new scores.",
                mean_phases={m:{k:mean(v["data"][m][k] for v in used) for k in
                       ("until_first_s","phase_s","finish_s","net_wait_s","overlap_s","total_s")}
                       for m in ARMS} if used else {})


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--include-follow-up",action="store_true")
    opt=parser.parse_args()
    blocks=ORDINARY+(tuple(range(28,32)) if opt.include_follow_up else ())
    report=summarize([trial(n) for n in blocks])
    write(opt.out,report)
    print(report["reasons"])
    for row in report["rows"]:
        if "peers" not in row:
            continue
        print(row["group"],*(round(row[k],2) for k in
            ("group_break_even_without_spares_s","with_three_spares_s","predicted_group_limit_s")),
            *(round(row["peers"][m]["measured"]["phase_s"],2) for m in PAPERS))
