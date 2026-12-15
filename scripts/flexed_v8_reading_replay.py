"""Replay real evidence-only replies without issuing a single request.

The raw camera receives the same attachments. Metadata is discarded only
after classifying the channel. No action or grant is read from a Probe.
Acceptance by the original scorer remains a separate, post-hoc field.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.commission import agrees,reader_shape,FilterSurvey
from research.flexed_v8.continuation import sensor_only,authorize,checked,follow,plan_references
from research.flexed_v8.history import digest
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Ledger,resolve_station
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_mobile_analysis import BASE,audit
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_row import public_controls


def attachments(d,call):
    ids=shown_ids(call["input"])
    if len(ids)!=len(call["image_sha256"]) or len(ids)!=len(set(ids)):
        raise ValueError("Changed attachment count")
    result={}
    for pic,h in zip(ids,call["image_sha256"]):
        r=read(d/(pic+".json"))
        if (r["sha256"]!=digest(d/(pic+".jpg")) or h!=r["sha256"] or r["image_id"]!=pic
                or r["received"]>call["dispatched_monotonic_seconds"]):
            raise ValueError("Changed or future exposure")
        result[pic]=r
    return result


def corruption_checks(reply,sites):
    if not isinstance(reply,dict) or not reply.get("records"):
        return
    for v in ({"work":None},{"report":{}},{"stop":True},{"immediate":True},
              {"action":{"type":"move","immediate":True}},{"status":{"work":None}},
              {"action":{"type":"submit"}},{"next_action":{"op":"abort"}}):
        damaged=dict(reply,**v)
        if sensor_only(damaged,sites) is not damaged:
            raise ValueError("An interruption became a read-only result")


def projection(original,views,meta,b,received):
    before=deepcopy(original)
    out=sensor_only(original,b.sites)
    if (original!=before or out.get("records")!=original.get("records")
            or out is not original and set(out)!={"records"}):
        raise ValueError("Changed a reading or issued a command")
    corruption_checks(original,b.sites)
    ids=[r["image_id"] for r in views]
    if (len(ids)!=len(set(ids)) or not set(ids)<=set(meta)
            or any(meta[t["image_id"]]["key"]!=t["view"] for t in views)):
        raise ValueError("Unbound picture")
    if not isinstance(out.get("records"),list):
        return out,[]
    rows=out["records"]
    if (any(not isinstance(r,dict) or r.get("evidence_image_id") not in ids for r in rows)
            or len({r["evidence_image_id"] for r in rows})!=len(rows)):
        return out,[]
    # Validate only observed records. Never let an ancillary field grant
    # work or make a missing observation eligible.
    permitted=deepcopy(b)
    keys=permitted.accept(dict(records=rows),meta,received)
    return out,keys if not (permitted.conflict or permitted.violations) else []


def replay(root,arm):
    cfg=read(root/"registration.json")["config"]
    f=root/arm
    audit(f,cfg)
    p=f/"private/robot"
    sensor=public_controls(cfg)["inspection"]
    calls=lines(p/"model_calls.jsonl")
    env=calls[0]["input"]["scene_conditions"]
    sites=tuple(k for k in env["service_poses"] if k.startswith("S"))
    b=Ledger(sites,env["state_version"],schema=sensor)
    receipts={r["call"]:r for r in lines(p/"scheduler.jsonl") if r["event"]=="receipt"}
    authorized=False
    robot=None
    first=calls[0].get("output") or {}
    if (arm=="flexed" and isinstance(sensor,Inspection) and "stage_history_sha256" in cfg):
        g=Intention().update(sites,plan_references(first,sites),{},False,rule=sensor.rule)
        robot=SimpleNamespace(separate_grants=True,ledger=b,intent=g,epoch=b.epoch,
               scene={"catalog":{"scene_conditions":env}},log=lambda *a,**k:None,
               resolve=lambda x:resolve_station(x,env["service_poses"]),fresh=lambda:True)
        b.offer=g.order
        authorize(robot,first,first=True)
        authorized=robot.stage_plan is not None
    result=[]
    for i,c in enumerate(calls,1):
        data=c["input"]
        q=data.get("question_photos")
        answer=c.get("output") or {}
        t=c["return_monotonic_seconds"]
        shown=attachments(p,c)
        if q:
            out,keys=projection(answer,q,shown,b,t)
            extra="status" if isinstance(answer.get("status"),str) else (
                   "other" if set(answer)-{"records"} else "none")
            prev=receipts.get(i,{}).get("accepted",[])
            item=dict(group=root.name,arm=arm,call=i,width=len(q),kind=extra,error=bool(c.get("error")),
                      prior=len(prev),typed=len(keys),projection=out is not answer,clean=set(out)=={"records"},
                      same=set(keys)==set(prev),plan=None)
            if authorized and i==2 and not c.get("error"):
                branch=deepcopy(robot)
                branch.ledger=deepcopy(b)
                if checked(branch,out,data,shown):
                    accepted=branch.ledger.accept(out,shown,t)
                    program=dict(stage=branch.stage_plan,views=[r["view"] for r in q],ids=[r["image_id"] for r in q])
                    next_action=follow(branch,program,out)
                    goal=next_action.get("action",{}).get("goal")
                    if goal and not branch.ledger.permits(goal):
                        raise ValueError("A read permitted an unconfirmed goal")
                    item["plan"]=dict(accepted=len(accepted),permitted_goal=goal,covered=sorted(branch.ledger.rows))
            if len(q)==1 and isinstance(sensor,FilterSurvey) and arm=="flexed":
                w=first.get("work") or {}
                if w.get("tests"):
                    try:
                        tests=sensor.bind_tests(w["tests"])
                    except (TypeError,ValueError):
                        tests=None
                    if tests:
                        ok=lambda x:reader_shape(x,q[0]["image_id"]) and agrees(tests,x,q[0]["image_id"])
                        item.update(prior_filter=ok(answer),projected_filter=ok(out))
            # Post-hoc only. The planner never gets the final score or masks.
            masks=read(f/"masks.json")
            report=(read(f/"result.json").get("report") or {}).get("records") or []
            if isinstance(out.get("records"),list):
                def confirmed(r):
                    pic=r.get("evidence_image_id")
                    if pic not in masks or not masks[pic]["valid"] or pic not in shown:
                        return False
                    def bound(row):
                        src=row.get("evidence_image_id")
                        if type(src) is not str or not src.isalnum() and not src.replace("_","").isalnum():
                            return None
                        if src not in masks or not masks[src]["valid"]:
                            return None
                        evidence=read(p/(src+".json"))
                        physical=((row.get("facts") or {}).get("reading") or {}).get("asset_id")
                        key=evidence["key"]
                        if row.get("object_id") not in (key,physical):
                            return None
                        return key
                    return bool(bound(r) and any(bound(rr)==bound(r) and rr.get("facts")==r.get("facts")
                                for rr in report))
                item.update(matches_later_report=sum(bool(confirmed(r)) for r in out["records"] if isinstance(r,dict)))
            result.append(item)
        # Advance only with actually accepted records. Never use a projected
        # acceptance to condition subsequent real answers on a different past.
        if i in receipts and receipts[i]["accepted"]:
            keys=set(receipts[i]["accepted"])
            rows=[r for r in answer.get("records",[]) if isinstance(r,dict) and
                  (shown.get(r.get("evidence_image_id"),{}).get("key") in keys)]
            b.accept(dict(records=rows),shown,t)
    return result


def evaluate(ids):
    rows=[]
    for n in ids:
        root=BASE/("row-cross%02d"%n)
        for arm in read(root/"registration.json")["config"]["order"]:
            rows.extend(replay(root,arm))
    return dict(dispatches=0,new_grades=0,groups=ids,records=rows,
        counts={m:dict(total=len(subset),failed=sum(r["error"] for r in subset),
          metadata=sum(r["kind"]=="status" for r in subset),
          previously_taken=sum(r["kind"]=="status" and r["prior"]>0 for r in subset),
          verified_metadata=sum(r["kind"]=="status" and r["typed"]==r["width"] and r["clean"] for r in subset))
          for m in ("srdrone","typefly","flexed") for subset in [[q for q in rows if q["arm"]==m]]})


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--last",type=int,required=True)
    args=ap.parse_args()
    if not 1<=args.last<=31:
        ap.error("Unregistered diagnostic range")
    result=evaluate([n for n in range(1,args.last+1) if n!=11])
    write(args.out,result)
    print(result["counts"])
    for q in result["records"]:
        if q.get("plan") or q.get("projected_filter")!=q.get("prior_filter"):
            print(q)
