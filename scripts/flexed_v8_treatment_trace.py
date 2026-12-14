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
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit
from scripts.flexed_v8_mobile_integrity import paused_evidence
from scripts.flexed_v8_packet_replay import verified

FAMILY=("flexed","priority-first","stationary-first","without-history")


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
                     consent=next(({k:v.get(k) for k in ("on_owed","on_order","finish")}
                         for v in log if v["event"]=="work-update" and v["call"]==e["step"]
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
    return dict(row,status="observed" if row.get("front") else "no active grouped receipt")


def pair(a,b):
    x=a.get("front") or {}
    y=b.get("front") or {}
    match=bool(x and y and x["priority"] and y["priority"] and
        all(x[key]==y[key] for key in ("fields","station","advice","on_return","immediate","prompt")))
    return dict(left=a["name"],right=b["name"],both_passed=a["pass_ok"] and b["pass_ok"],
             same_applicable_advice=match,same_images=bool(x and y and x["attachments"]==y["attachments"]),
             different_deferral=bool(x and y and x["postponed"]!=y["postponed"]),
             seconds_difference=a["cost"]-b["cost"])


def summarize(group):
    reg=BASE/group/"registration.json"
    cfg=read(reg)["config"]
    if (not cfg["policy"].get("strict_sweep_receipt") or
            not all((BASE/group/k/"digests.json").exists() for k in cfg["order"])):
        raise ValueError("Expected a complete registered receipt comparison")
    records=[around(BASE/group/k,cfg) for k in FAMILY]
    if len({z["prompt"] for z in records if z.get("prompt")})>1:
        raise ValueError("Unshared initial prompt")
    return dict(group=group,registry=digest(reg),script=digest(Path(__file__)),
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
        print(z)
