"""Replay the same *actual* last front response for three controller settings.

One observation cut per enhanced arm. Only the original instruction,
attached photos and signed service data up to its return enter the decision.
No labels, future moves, service times or other arms' outcomes enter it.
No historical grant is broadened, no call is dispatched and no flight is inferred.
"""
from argparse import ArgumentParser
from pathlib import Path
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.mobile import Ledger,State
from research.flexed_v8.intent import Intention,local_action
from research.flexed_v8 import many_released
from research.flexed_v8.released_order import delegated
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_release_order import legs
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE


def options(ep,cfg,h,optimizer=many_released.choose):
    check=verified(ep)
    reg=ep.parent/"registration.json"
    if (cfg!=read(reg)["config"] or cfg.get("study")!="development" or not cfg["policy"].get("many_order")
            or digest(reg)!=read(check("start.json"))["registration"]
            or digest(Path(cfg["history"]))!=read(reg)["files"][cfg["history"]]
            or h!=read(cfg["history"])):
        raise ValueError("Unverified program, history or prior delegation")
    flight=check("private/flight/flight.jsonl")
    first=lines(flight)[0]
    sites=tuple(k for k in first["goals"] if k.startswith("S"))
    ledger=Ledger(sites,first["epoch"])
    history=Intention()
    log=lines(check("private/robot/scheduler.jsonl"))
    accepted={r["call"]:r for r in log if r["event"]=="receipt"}
    grants={r["call"]:r for r in log if r["event"]=="work-update"}
    stream=lines(check("private/robot/model_calls.jsonl"))
    for i,q in enumerate(stream,1):
        if q.get("error"):
            return dict(reason="interrupted-before-release",arm=ep.name)
        seen=exposures(check,q)
        stamp=accepted[i]
        reply=q["output"]
        prev=history
        new=ledger.accept(reply,seen,stamp["t"])
        history=prev.update(sites,reply,ledger.facts,ledger.conflict)
        ledger.offer=history.order
        available=[v.name for v in ledger.outstanding]
        if (new!=stamp["accepted"] or stamp["t"]<q["return_monotonic_seconds"]
            or available!=stamp["remaining"] or history.on_owed!=grants[i]["on_owed"]
            or history.on_order!=grants[i]["on_order"] or not grants[i].get("many_order")
            or ledger.conflict or ledger.violations or list(history.order)!=stamp["offer"]):
            raise ValueError("Different ledger at release")
        if not all(k in ledger.facts for k in sites):
            continue
        at=q["input"]["geometry"]["station"]
        goal=(reply.get("action") or {}).get("goal")
        action=reply.get("action") or {}
        src=q["input"]["current_image_id"]
        permission=delegated(prev,history,ledger,action,reply,at,goal,stamp["t"],many=True)
        info=dict(arm=ep.name,scope=list(history.order),site=at,due=available,index=i,
                prior_grant=prev.on_order and prev.on_owed,now_grant=history.on_order and history.on_owed,
                kind=action.get("type"),goal=goal,permission=permission,
                accepted_now=new,receipt=digest(ep/"digests.json"),prompt=q["instructions_sha256"])
        if (at not in sites or len(available)<3 or at not in new or ledger.rows[at]["evidence_image_id"]!=src):
            return dict(info,reason="no-supported-position")
        if not permission:
            local=local_action(history,prev,at,reply,ledger,src)
            return dict(info,reason="local-consent" if local else "no-delegated-move",
                        choices={k:local or goal for k in ("disabled","nearest","experience")})
        _,travel=legs(flight,ep.parent.name,stamp["t"])
        s=State(history.order,ledger.facts,at,0.,first["until"]-stamp["t"],cfg["per_arm"]-i,
                0,cfg["motion_budget"]-travel)
        proposed={k:optimizer(s,goal,first["goals"],h,cfg["policy"],mode)
                  for k,mode in (("nearest","without-history"),("experience","flexed"))}
        choices={k:v["selected"] for k,v in proposed.items()}
        choices["disabled"]=goal
        return dict(info,reason=proposed["experience"]["why"],choices=choices,prices=proposed,
            left_s=s.remaining,left_motion=s.motion_left,left_sends=s.sends,
            note="Choice before platform recheck. No map result or movement transferred.")
    return dict(reason="no-front-completion",arm=ep.name)


def review(group,optimizer=many_released.choose):
    p=BASE/group
    cfg=read(p/"registration.json")["config"]
    h=read(cfg["history"])
    if any(group in k for k in h["sources"]):
        raise ValueError("Same-world price source")
    rows=[]
    for name in cfg["order"]:
        if name in ("typefly","srdrone","original","common"):
            continue
        item=options(p/name,cfg,h,optimizer)
        # Record the actual subsequent behavior only after the choice.
        if item.get("index"):
            log=lines(p/name/"private/robot/scheduler.jsonl")
            cut=next(e["t"] for e in log if e["event"]=="receipt" and e["call"]==item["index"])
            step=next((e for e in log if e["event"]=="released-order" and e["step"]==item["index"]),None)
            physical=lines(p/name/"private/flight/flight.jsonl")
            item["post"]=dict(recheck=step.get("why") if step else None,
                first=next((e["key"] for e in physical if e["event"]=="move_start"
                     and e["key"].startswith("D") and e["t"]>=cut),None))
        rows.append(item)
    return rows


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=review(args.group)
    write(args.out,dict(rows=rows,program=digest(Path(__file__)),pricing=digest(Path(many_released.__file__)),
             scope="Position-level calculations only, no clock or success transferred."))
    for r in rows:
        print(r["arm"],r["reason"],r.get("choices"),r.get("post"))
