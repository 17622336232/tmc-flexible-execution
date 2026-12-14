"""Identify comparable priority instructions using only the preserved dispatches.

Compute a comparison only when warranted. A common template or route alone
cannot turn two natural model calls into a controlled causal contrast.
This is a post-execution analysis and cannot be imported by the controller.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.mobile import resolve_station
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit,overlap_at
from scripts.flexed_v8_mobile_integrity import paused_evidence
from scripts.flexed_v8_packet_replay import verified

FAMILY=("flexed","priority-first","stationary-first","without-history","early-group")


def around(ep,cfg):
    """Find the first nonterminal grouped question, even if it fails."""
    file=verified(ep)
    measure=audit(ep,cfg)
    grade=read(file("grade.json"))
    calls=lines(file("private/robot/model_calls.jsonl"))
    log=lines(file("private/robot/scheduler.jsonl")) if (ep/"private/robot/scheduler.jsonl").exists() else []
    recovered=paused_evidence(ep,cfg,grade["strict"])
    jobs,body,_=clock_data(ep)
    if any(v["input"]["authorized_task"]!=cfg["instruction"] for v in calls):
        raise ValueError("Different ordinary mission")
    row=dict(name=ep.name,seal=digest(ep/"digests.json"),pass_ok=grade["strict"],
         issued=len(jobs),seconds=measure["elapsed_s"],cost=measure["restricted_s"],
         wait=measure["wait_s"],body=measure["body_s"],decision_ms=measure["decision_ms"],
         route=measure["route"],failures=grade["failures"],admitted=len(grade["adopted"]),
         before=sum(v["exposure_before_return"] for v in grade["adopted"]),
         turns=[],grouping=[],choices=[],recovered=recovered)
    for e in log:
        if e["event"]=="survey-choice" and e["selected"]=="combine":
            proof=e["proof"]
            row["grouping"].append(dict(step=e["step"],packets=proof.get("packets"),
                    rule=e["why"],gain=e.get("value",{}).get("gain_s"),seconds=proof["seconds"],
                    motion=proof["motion"],slots=proof["sends"]))
        if e["event"] in ("detail-choice","released-order","landed-order"):
            q=e.get("price") or e.get("value") or {}
            row["choices"].append(dict(event=e["event"],call=e["step"],proposed=e.get("suggested"),
                     selected=e.get("selected"),why=e.get("why"),gain=q.get("gain_s"),
                     nearest=e.get("nearest"),pending=e.get("pending"),source=q.get("support"),
                     consent=next(({k:v.get(k) for k in ("on_owed","on_order","on_pair","finish")}
                         for v in log if v["event"]=="work-update" and v["call"]==e["step"]-int(e["event"]=="detail-choice")
                         and v["t"]<=e["t"]),None),
                     cancelled=any(v["event"]=="detail-cancelled" and v["step"]==e["step"] for v in log),
                     paired=any(v["event"]=="detail-input" and v["step"]==e["step"] for v in log)))
    if not calls:
        return dict(row,status="not dispatched")
    row["prompt"]=calls[0]["instructions_sha256"]
    receipts={v["call"]:v for v in log if v["event"]=="receipt"}
    grants={v["call"]:v for v in log if v["event"]=="work-update"}
    headers={v["step"]:v for v in log if v["event"]=="sweep-ready"}
    for a,b,_,n in jobs:
        q=calls[n-1]
        inp=q["input"]
        site=inp["geometry"]["station"]
        fields=[v["station"] for v in inp.get("pending_surveys",[])]
        current=headers.get(n)
        rec=receipts.get(n,{})
        reply=q.get("output") or {}
        cmd=reply.get("action") or {}
        to=resolve_station(cmd.get("goal"),inp["scene_conditions"]["service_poses"])
        overlap=sum(max(0.,min(b,y)-max(a,x)) for x,y,_,_ in body)
        turn=dict(number=n,at=site,asked=fields,accepted=rec.get("accepted",[]),action=cmd.get("type"),to=to,
            immediate=cmd.get("immediate") is True,status=(q.get("error") or {}).get("code","ok"),
            service_s=b-a,overlap_s=overlap,attachments=len(q["image_sha256"]),
            debt=rec.get("remaining",[]),approval=grants.get(n,{}).get("on_owed"))
        row["turns"].append(turn)
        if not current or current.get("packet",1)!=0 or row.get("front"):
            continue
        launched=[v for v in log if v["event"] in ("advance","advance-followup") and v["step"]==n]
        if ep.name=="stationary-first" and launched:
            raise ValueError("First packet departed despite ablation")
        ahead=[(k,x,y) for x,y,z,k in body if z=="move" and a<=x<b and k.startswith("S")]
        material=[]
        for k,x,y in ahead:
            # Only the first exposure before another departure can qualify.
            following=next(((l,t,mode,p) for l,t,mode,p in body if l>=y),None)
            if following is None or following[2:]!=("photo",k):
                material.append(dict(site=k,received=False,used=False,source=False))
                continue
            event=next(t for t in lines(file("private/flight/flight.jsonl"))
                       if t["event"]=="camera_end" and t["key"]==k and t["t"]==following[1])
            src=read(file("private/flight/"+event["name"]+".json"))
            delivery=grade["evidence"].get(k,{})
            used=bool(grade["strict"] and delivery.get("exposure")==event["name"]
                      and delivery.get("call",0)>n)
            material.append(dict(site=k,received=src["received"]<b,used=used,
                  source=event["name"],arrival_before_s=b-src["received"]))
        witnessed=any(z["received"] for z in material)
        parent=grants.get(n-1,{})
        right=bool(parent.get("on_owed") and turn["approval"] and parent["scope"]==grants[n]["scope"])
        priority=bool(cmd.get("type")=="move" and to and to.startswith("D") and to in turn["debt"]
                  and not rec["violations"] and not rec["conflict"] and not reply.get("report"))
        deferred=next((z for z in log if z["event"]=="postponed" and z["step"]==n),None)
        available=bool(priority and right and witnessed and not turn["immediate"])
        if deferred and (not available or deferred["site"]!=to or ep.name=="priority-first"
                    or not any(w["received"] and w["source"]==deferred["exposure"] for w in material)):
            raise ValueError("Unjustified deferral")
        used=bool(priority and grade["strict"] and grade["evidence"].get(to,{}).get("call",0)>n)
        local=next((z["reason"] for z in log if z["event"]=="sweep-rejoin-denied"),None)
        postponed_used=bool(deferred and used and any(z["used"] and z["received"] for z in material))
        row["front"]=dict(call=n,station=site,fields=current["group"],advice=to,priority=priority,
             on_return=right,immediate=turn["immediate"],earlier=witnessed,advance=material,
             work_permit_and_image=available,postponed=bool(deferred),requested_delivered=used,
             complete_chain=postponed_used,rejoin_failure=local,
             prompt=q["instructions_sha256"],attachments=q["image_sha256"])
    if abs(sum(x["service_s"]-x["overlap_s"] for x in row["turns"])-row["wait"])>1.e-5:
        raise ValueError("Clock decomposition failed")
    if cfg["policy"].get("guarded_detail_route"):
        row["closeups"]=interval(ep,cfg,grade,calls,log,jobs,body)
        row["same_prefix"]=both_at_choice(ep,cfg)
    return dict(row,status="observed" if row.get("front") else "no active grouped receipt")


def both_at_choice(ep,cfg):
    """Offline policy comparison at the registered close-up event.

    Only prompt-independent history and the preceding query/receipt are
    used. The speaker's eventual ID answers, service times and all actions
    after the choice are not read into the policy.
    """
    from research.flexed_v8.detail_pair import route,select
    from research.flexed_v8.detail_route import cover
    from research.flexed_v8.mobile import Costs,State
    from scripts.flexed_v8_packet_replay import exposures
    from research.flexed_v8.intent import Intention
    from research.flexed_v8.mobile import Ledger
    import json
    if not cfg["policy"].get("guarded_detail_route"):
        return None
    check=verified(ep)
    proof=None
    with check("private/robot/scheduler.jsonl").open() as f:
        for line in f:
            event=json.loads(line)
            if event["event"]=="detail-choice":
                proof=event
                break
    if not proof or len(proof["pending"])!=2:
        return None
    number=proof["step"]
    p=Path(cfg["history"])
    h=read(p)
    if (digest(p)!=read(ep.parent/"registration.json")["files"][str(p)] or
         any(r["layout"]>=cfg["id"] for r in h["read_pairs"])):
        raise ValueError("A current observation entered history")
    grant=Intention()
    with check("private/robot/model_calls.jsonl").open() as f:
        for i in range(1,number):
            q=json.loads(next(f))
            if i==1:
                scene=q["input"]["scene_conditions"]
                goals=scene["service_poses"]
                ledger=Ledger(tuple(k for k in goals if k.startswith("S")),scene["state_version"])
            if q.get("error") or q["return_monotonic_seconds"]>proof["t"]:
                raise ValueError("No earlier receipt")
            ledger.accept(q["output"],exposures(check,q),q["return_monotonic_seconds"])
            grant=grant.update(ledger.sites,q["output"],ledger.facts,ledger.conflict)
            ledger.offer=grant.order
    if not all((grant.on_owed,grant.on_order,grant.on_pair)) or ledger.conflict or ledger.violations:
        raise ValueError("Incomplete consent")
    start=read(check("result.json"))["started"]
    spent=0.
    moved=None
    with check("private/flight/flight.jsonl").open() as f:
        for line in f:
            event=json.loads(line)
            if event["t"]>proof["t"]:
                break
            if event["event"]=="move_start":
                moved=event["t"]
            elif event["event"]=="move_end":
                spent+=event["t"]-moved
                moved=None
            if event["event"]=="camera_end" and event["name"]==proof["first"]:
                if event["key"]!=proof["at"]:
                    raise ValueError("Mismatched first source")
                break
        else:
            raise ValueError("Missing exposure")
    if event.get("name")!=proof["first"] or event["event"]!="camera_end" or moved is not None:
        raise ValueError("Unverified temporal cut")
    s=State(grant.order,ledger.facts,proof["at"],0.,start+cfg["deadline"]-proof["t"],
            cfg["per_arm"]-number+1,3,cfg["motion_budget"]-spent,verified_finish=grant.on_finish)
    if list(route(s))!=proof["pending"]:
        raise ValueError("Changed scope")
    opt=cfg["policy"]
    via=proof["via"]
    if via and cover(s,via,opt)!=proof["contingency"]:
        raise ValueError("Unmatched lost-transfer budget")
    if via and not proof["contingency"]["ok"]:
        return dict(fixed="single",history="single",reason="shared-budget")
    cuts={}
    for method in ("flexed","without-history"):
        c=Costs(goals,dict(h,leg_span=opt["leg_span"]))
        cuts[method]=select(s,c,opt,method,via=via)
    if cuts["flexed"].get("proof")!=cuts["without-history"].get("proof"):
        raise ValueError("Different methods received different candidates")
    return dict(fixed=cuts["without-history"]["selected"],history=cuts["flexed"]["selected"],
                via=via,pending=proof["pending"],first=proof["first"],prior=digest(p),
                forecast=cuts["flexed"].get("value"),scope="Frozen development history only. "
                "Current-episode updates are excluded here and retained in the actual controller.")


def interval(ep,cfg,grade,calls,log,jobs,body):
    """Separate two-ID service from the price of reaching and leaving it.

    Only after delivery. The same nominal itinerary is insufficient to
    map the response or photos from one full trajectory onto another.
    """
    if not grade["strict"]:
        return dict(supported=False,why="failed")
    answers=grade["evidence"]
    due=[k for k in answers if k.startswith("D")]
    if len(due)!=2:
        return dict(supported=False,why="other-field-count")
    poses=[k for _,_,mode,k in body if mode=="photo" and k.startswith("D")]
    if len(poses)!=2 or set(poses)!=set(due):
        return dict(supported=False,why="other-exposures")
    check=verified(ep)
    photos=[read(check("private/flight/"+answers[k]["exposure"]+".json")) for k in poses]
    if [x["key"] for x in photos]!=poses:
        raise ValueError("Report and camera pose differ")
    first,second=[answers[k]["call"] for k in poses]
    number=second-first+1
    if (second!=len(jobs) or number not in (1,2) or
            any(v["call"]>=first for k,v in answers.items() if k.startswith("S"))):
        return dict(supported=False,why="different-tail")
    last=calls[second-1]["output"]
    action=last.get("action") or {}
    home=resolve_station(action.get("goal"),calls[second-1]["input"]["scene_conditions"]["service_poses"])
    if action.get("type")!="move" or home!="H":
        return dict(supported=False,why="different-terminal-intent")
    grants=[e for e in log if e["event"]=="work-update" and e["call"]==first-1]
    rights=bool(len(grants)==1 and all(grants[0].get(k) for k in ("on_owed","on_order","on_pair")))
    before,=[v for v in log if v["event"]=="receipt" and v["call"]==first-1]
    if set(before["remaining"])!=set(poses) or before["conflict"] or before["violations"]:
        return dict(supported=False,why="different-obligations")
    sources=[p["exposure"] for p in (answers[k] for k in poses)]
    rays=lines(check("private/flight/flight.jsonl"))
    issued=[j for j in jobs if j[3]>=first]
    begin=next(e["t"] for e in rays if e["event"]=="camera_end" and e["name"]==sources[0])
    ending=issued[-1][1]
    if (not before["t"]<=photos[0]["camera_begin"]<begin<=issued[0][0] or
        not begin<photos[1]["camera_begin"]<=photos[1]["received"]<=issued[-1][0]):
        raise ValueError("No ordered exposure sequence")
    aligned=[j for j in body if begin<=j[0] and j[1]<=ending]
    if (not aligned or aligned[-1][2:]!=("photo",poses[1]) or
        any(mode!="move" for _,_,mode,_ in aligned[:-1])):
        return dict(supported=False,why="unmatched-body")
    r=read(check("result.json"))
    service=sum(b-a for a,b,_,_ in issued)
    overlap=overlap_at(issued,aligned,ep.name)
    body_s=sum(b-a for a,b,_,_ in aligned)
    physical_price=ending-begin
    other=physical_price-service+overlap-body_s
    if other<-.001:
        raise ValueError("Overlapping resource charge counted twice")
    prefix=begin-r["started"]
    tail=grade["elapsed_s"]-prefix-physical_price
    setup=sum(sum(q.get("preparation_seconds",{}).values()) for q in calls[first-1:])
    if tail<=0 or setup>other+.02:
        raise ValueError("Unmeasured setup or no verified return interval")
    return dict(supported=True,stops=poses,confirmed_both=rights,via=[k for a,b,mode,k in aligned if mode=="move"],
            before_s=prefix,charged_s=physical_price,return_s=tail,body_s=body_s,service_s=service,overlap_s=overlap,
            wait_s=service-overlap,setup_s=setup,other_s=other,questions=number,
            on_same_clock={str(t):body_s+other+number*t-overlap_at(issued,aligned,ep.name,t) for t in (3.5,6,9)},
            disclosed_pair=bool(calls[first-1]["input"].get("pending_details")),
            public_instruction=cfg["id"],sources=sources)


def closeup_difference(a,b):
    x=a.get("closeups") or {}
    y=b.get("closeups") or {}
    if not x.get("supported") or not y.get("supported"):
        return None
    same=all(x[k]==y[k] for k in ("stops","via","public_instruction")) and x["confirmed_both"] and y["confirmed_both"]
    if not same:
        return None
    fields=("before_s","charged_s","return_s","body_s","service_s","overlap_s","wait_s","other_s","questions")
    change={k:y[k]-x[k] for k in fields}
    if abs(sum(change[k] for k in ("before_s","charged_s","return_s"))-(b["seconds"]-a["seconds"]))>1.e-6:
        raise ValueError("Mixed intervals")
    return dict(right_minus_left=change,different_count=x["questions"]!=y["questions"],
            read_interval_same_clock={k:y["on_same_clock"][k]-v for k,v in x["on_same_clock"].items()})


def pair(a,b):
    x=a.get("front") or {}
    y=b.get("front") or {}
    match=bool(x and y and x["priority"] and y["priority"] and
        all(x[key]==y[key] for key in ("fields","station","advice","on_return","immediate","prompt")))
    return dict(left=a["name"],right=b["name"],both_passed=a["pass_ok"] and b["pass_ok"],
             same_applicable_advice=match,same_images=bool(x and y and x["attachments"]==y["attachments"]),
             different_deferral=bool(x and y and x["postponed"]!=y["postponed"]),
             seconds_difference=a["cost"]-b["cost"],closeup=closeup_difference(a,b))


def crossover(single,joint,calibration):
    """Vary the terminal joint service only, with zero post-dispatch overlap.

    Use only earlier calibration. These are conditional algebraic changes,
    not outcomes or frequencies of beating a policy on a new task.
    """
    from statistics import mean,median
    from math import isfinite
    diff=closeup_difference(single,joint)
    if not diff:
        return None
    one,two=single["closeups"],joint["closeups"]
    if (not single["pass_ok"] or not joint["pass_ok"] or (one["questions"],two["questions"])!=(2,1)
            or one["disclosed_pair"] or not two["disclosed_pair"] or abs(two["overlap_s"])>1.e-6):
        return None
    if (not calibration or len({v["group"] for v in calibration})!=len(calibration)
            or not all(v["ok"] is True and isfinite(v["duration"]) and v["duration"]>0 for v in calibration)):
        raise ValueError("Cannot silently omit a failed or repeated fixed-photo attempt")
    prior=[v["duration"] for v in calibration]
    observed=two["service_s"]
    by_phase={"closeup":diff["right_minus_left"]["charged_s"],"mission":joint["seconds"]-single["seconds"]}
    result={}
    for phase,delta in by_phase.items():
        threshold=observed-delta
        summary=dict(mean=mean(prior),median=median(prior))
        if len(prior)>=5:
            summary["last_five_mean"]=mean(prior[-5:])
        result[phase]=dict(observed_joint_minus_single_s=delta,break_even_s=threshold,
                        joint_minus_single_s={k:v-threshold for k,v in summary.items()},
                        above=sum(t>threshold for t in prior),below=sum(t<threshold for t in prior),
                        ties=sum(t==threshold for t in prior))
    return dict(issued_joint_s=observed,prior_calibrations=len(prior),prior_seconds_s=summary,
           results=result,scope="Unchanged response and movements, changing one unoverlapped terminal duration only.")


def summarize(group):
    reg=BASE/group/"registration.json"
    cfg=read(reg)["config"]
    if (not cfg["policy"].get("strict_sweep_receipt") or
            not all((BASE/group/k/"digests.json").exists() for k in cfg["order"])):
        raise ValueError("Expected a complete registered receipt comparison")
    family=FAMILY+("common",) if cfg["policy"].get("guarded_detail_route") else FAMILY
    records=[around(BASE/group/k,cfg) for k in family if k in cfg["order"]]
    if len({z["prompt"] for z in records if z.get("prompt")})>1:
        raise ValueError("Unshared initial prompt")
    by={r["name"]:r for r in records}
    changed=None
    if "flexed" in by and "without-history" in by and cfg["policy"].get("guarded_detail_route"):
        prior=Path(cfg["history"])
        if digest(prior)!=read(reg)["files"][str(prior)]:
            raise ValueError("Unsealed calibration")
        h=read(prior)
        if any(str(BASE/group)+"/" in name for name in h["sources"]):
            raise ValueError("Current observations in prior")
        changed=crossover(by["flexed"],by["without-history"],h["released_detail_pairs"])
    return dict(group=group,registry=digest(reg),script=digest(Path(__file__)),crossover=changed,
                rows=records,pairs=[pair(a,b) for a,b in combinations(records,2)],
                scope="Natural dialogue diagnostic. Same recommended ID is not the same service clock or full prompt state. "
                      "An opportunity requires the joint resource and quality checks in addition to consent and an image.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=summarize(a.group)
    write(a.out,result)
    for z in result["rows"]:
        v=z.get("front",{})
        print(z["name"],z["status"],z["pass_ok"],v.get("advice"),v.get("earlier"),
              v.get("postponed"),v.get("complete_chain"),z["recovered"])
    for z in result["pairs"]:
        print(z["left"],z["right"],z["same_applicable_advice"],z.get("closeup"))
