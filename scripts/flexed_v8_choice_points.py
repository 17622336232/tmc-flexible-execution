"""Reconstruct the last disclosed decision on a two-ID mobile return.

Committed past actions, not the post-seal answer key, determine this cut.
The suggested order, authorized alternatives and actual route remain
separate. A pose from a different course is a diagnostic, not an execution.
"""
from argparse import ArgumentParser
from pathlib import Path

from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention,local_action
from research.flexed_v8.mobile import Ledger,State,resolve_station
from research.flexed_v8.released_order import choose,delegated
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_packet_replay import exposures,verified
from scripts.flexed_v8_diagnostics import write


def available(ep):
    reg=ep.parent/"registration.json"
    cfg=read(reg)["config"]
    check=verified(ep)
    f=Path(cfg["history"])
    if (cfg["study"]!="development" or cfg["count"]!=6 or
            digest(reg)!=read(check("start.json"))["registration"] or
            digest(f)!=read(reg)["files"][str(f)]):
        raise ValueError("Changed source at cut")
    h=read(f)
    if any(str(ep.parent)+"/" in name for name in h["sources"]):
        raise ValueError("Overlapping historical observations")
    journal=lines(check("private/robot/scheduler.jsonl"))
    flight=lines(check("private/flight/flight.jsonl"))
    goals=flight[0]["goals"]
    order=tuple(k for k in goals if k.startswith("S"))
    receipts={v["call"]:v for v in journal if v["event"]=="receipt"}
    updates={v["call"]:v for v in journal if v["event"]=="work-update"}
    ledger=Ledger(order,flight[0]["epoch"])
    intent=Intention()
    history=lines(check("private/robot/model_calls.jsonl"))
    base=dict(layout=ep.parent.name,method=ep.name,source=digest(ep/"digests.json"))
    for i,q in enumerate(history,1):
        if q.get("error"):
            return dict(base,reason="failed before complete fronts")
        prior=intent
        receipt=receipts[i]
        m=q["input"]
        here=m["geometry"]["station"]
        photos=exposures(check,q)
        reply=q["output"]
        stamp=receipt["t"]
        names=ledger.accept(reply,photos,stamp)
        intent=prior.update(order,reply,ledger.facts,ledger.conflict)
        ledger.offer=intent.order
        due=[v.name for v in ledger.outstanding]
        if (names!=receipt["accepted"] or due!=receipt["remaining"] or stamp<q["return_monotonic_seconds"]
                or intent.on_owed!=updates[i]["on_owed"] or intent.on_order!=updates[i]["on_order"]
                or receipt["offer"]!=list(intent.order) or ledger.violations or ledger.conflict):
            raise ValueError("Mismatched evidence ledger")
        if not all(k in ledger.facts for k in order):
            continue
        goal=reply.get("action") or {}
        command=resolve_station(goal.get("goal"),goals) if goal.get("type")=="move" else None
        source=m["current_image_id"]
        base.update(call=i,due=due,question_at=here,kind=goal.get("type"),suggested=command,
                 order_granted=bool(intent.on_order and prior.on_order),
                 return_granted=bool(intent.on_owed and prior.on_owed),
                 width=len(m.get("pending_surveys",())) or 1)
        if (len(due)!=2 or not here.startswith("S") or here not in names or
                ledger.rows[here]["evidence_image_id"]!=source or any(not ledger.permits(k) for k in due)):
            return dict(base,reason="not a pair after the front receipt")
        issued=q["dispatched_monotonic_seconds"]
        _,body,_=clock_data(ep)
        # If a leg is already in progress, only reach its next physical
        # boundary. No move chosen after the receipt is an input.
        moves=[(a,b,k) for a,b,z,k in body if z=="move" and a<stamp]
        active=[(a,b,k) for a,b,k in moves if a>=issued]
        arrival=active[-1][1] if active else stamp
        now=max(stamp,arrival)
        at=moves[-1][2].split("-")[-1]
        if not at.startswith("S"):
            return dict(base,actual_at=at,reason="D commitment already underway")
        total=sum(b-a for a,b,k in moves)
        spent=sum(b-a for a,b,k in active)
        base.update(actual_at=at,stage_motion_s=spent,blocked_leg_s=now-stamp,
                    same_grant=prior==intent)
        if not delegated(prior,intent,ledger,goal,reply,here,command,now):
            local=None if at!=here else local_action(intent,prior,here,reply,ledger,source)
            return dict(base,reason="record with local authority" if local else "no order delegation",local=local)
        def options(pos,time,used):
            state=State(intent.order,ledger.facts,pos,0.,flight[0]["until"]-time,
                  cfg["per_arm"]-i,len(photos),cfg["motion_budget"]-used)
            result={v:choose(state,command,goals,h,cfg["policy"],v)
                        for v in ("flexed","without-history")}
            return dict(at=pos,seconds_left=state.remaining,motion_left=state.motion_left,
                        sends_left=state.sends,options=result)
        base.update(reason="authorized",observed=options(at,now,total))
        if active:
            base.update(if_waited=options(here,stamp,total-spent))
        return base
    return dict(base,reason="unresolved")


def study(group):
    root=BASE/group
    cfg=read(root/"registration.json")["config"]
    if not all((root/k/"digests.json").exists() for k in cfg["order"]):
        raise ValueError("All positions must be closed")
    results=[]
    for arm in cfg["order"]:
        if arm in ("srdrone","typefly","original"):
            continue
        e=root/arm
        info=available(e)
        if "call" in info:
            # Attach actual consequences only after the two choices are final.
            j=info["call"]
            t=next(r["t"] for r in lines(e/"private/robot/scheduler.jsonl")
                   if r["event"]=="receipt" and r["call"]==j)
            later=[(a,b,z,k) for a,b,z,k in clock_data(e)[1] if a>=t]
            info["observed_after"]=dict(command_path=[k for _,_,z,k in later if z=="move"],
                      return_seconds=sum(b-a for a,b,z,k in later if z=="move" and
                          (k=="H" or k.startswith("home-leg-"))))
        results.append(info)
    return dict(rows=results,program=digest(Path(__file__)),
            scope="Same current receipt. Diagnostic choices do not replace physical admission. "
                  "Undoing a prior movement would change the next observation. No counterfactual success.")


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("group")
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    table=study(args.group)
    write(args.out,table)
    for q in table["rows"]:
        print(q["method"],q["reason"],q.get("suggested"),q.get("actual_at"),
              {k:{z:p["selected"] for z,p in q[k]["options"].items()}
                    for k in ("observed","if_waited") if k in q})
