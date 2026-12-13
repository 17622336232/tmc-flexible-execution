"""Closed-ended audit of causal boundaries and non-private episode metrics.

Requires archived receipts, never launches a simulation or a model. Different
implementations are described separately. Never turn a faster failure into
completion, nor a scheduled action into proof that evidence was used.
"""
import argparse
import csv
from pathlib import Path
from statistics import median
from math import isclose
from research.flexed_v8.referee import read,lines,score,where
from research.flexed_v8.history import stats,digest
from research.flexed_v8.evidence import inspect_contract,Ledger,Photo,pending_mentions
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_attribution import fixed_order

FIELDS=("block","case","method","status","strict","elapsed_s","capped_s","wait_s","service_s",
        "overlap_s","physical_s","setup_s","other_s","calls","moves","photos","early_cited","intervention",
        "local_decision_ms","receipt_ms","controller_init_ms","joint_order","multi_source_calls","same_route_6s","error_categories")

def local_events(folder,grade):
    robot=folder/"private/robot"
    trace=lines(robot/"flex.jsonl")
    events=lambda name:[e for e in trace if e["event"]==name]
    replies=lines(robot/"model_calls.jsonl")
    physical=lines(robot/"physical.jsonl")
    gate=events("release-decision")
    combined=events("mixed-decision")
    choices=events("decision")
    actual=events("during-service")
    moves=events("activate-released-work")
    delayed=events("defer-unsent")
    summaries=events("summary")
    summary=summaries[0] if summaries else {}
    # This is a *per-episode* sequence. Check every material boundary for
    # which the current execution claims to have changed an actual decision.
    def prior(t):
        return [r for r in replies if r.get("return_monotonic_seconds",float("inf"))<=t]
    memory={}
    for event in events("memory-proposal"):
        if memory or event["step"]!=1 or len(prior(event["t"]))!=1:
            raise ValueError("Invalid memory proposal order")
        r=replies[0]
        data=r["input"]
        reply=r["output"]
        name=data["current_image_id"]
        meta=read(robot/(name+".json"))
        view=where(meta,read(folder/"result.json")["anchor"])
        sig=digest(robot/(name+".jpg"))
        if ([sig]!=r["image_sha256"] or meta["sha256"]!=sig or event["source"]!=name or event["origin"]!=view):
            raise ValueError("Unverified memory source")
        ledger=Ledger(inspect_contract(data["authorized_task"]),"audit")
        frame=Photo(name,view,sig,meta["ros_stamp"],"audit")
        receipt=ledger.bind([frame],r["dispatched_monotonic_seconds"],"audit")
        returned=ledger.accept(receipt,reply,r["return_monotonic_seconds"],"audit")
        items=pending_mentions(ledger.contract,ledger.facts,reply,returned,view)
        if not items or sorted(q.name for q in items)!=event["fields"]:
            raise ValueError("Memory was not a confirmed proposal")
        memory={q.name:event["t"] for q in items}
    def offers(t):
        return {name for name,since in memory.items() if since<=t}|{q[0] for r in prior(t) for q in (r.get("output") or {}).get("work",[]) or []
                if isinstance(q,list) and q and isinstance(q[0],str)}
    actions=[]
    for e in actual:
        s=replies[e["service"]-1]
        if not (s["dispatched_monotonic_seconds"]<=e["t"]<s["return_monotonic_seconds"]):
            raise ValueError("Advanced work outside confirmed dispatch")
        active=[c for c in choices if c["t"]<e["t"] and c["selected"]=="advance"]
        if not active or not active[-1]["proof"]["advance"]["admitted"]:
            raise ValueError("No schedule witness for advanced work")
        if not set(active[-1]["obligations"])<=offers(active[-1]["t"]):
            raise ValueError("Unconfirmed proposed scope")
        act=next((a for a in physical if a["kind"]=="move" and a["start"]>=e["t"]),None)
        if act and act["start"]<s["return_monotonic_seconds"]:
            actions.append("early-turn" if e["return_only"] else "advance")
    for e in delayed:
        before=[c for c in choices if c["t"]<e["t"] and c["selected"]=="defer"]
        if not before or not before[-1]["proof"]["defer"]["admitted"]:
            raise ValueError("No schedule witness for deferred work")
        if not set(before[-1]["obligations"])<=offers(e["t"]):
            raise ValueError("Unconfirmed deferred scope")
        next_call=next((r for r in replies if r["dispatched_monotonic_seconds"]>=e["t"]),None)
        earlier=digest(robot/(e["photo"]+".jpg"))
        if next_call and earlier in next_call["image_sha256"] and len(next_call["image_sha256"])>1:
            actions.append("defer")
        else:
            actions.append("defer-unconsumed")
    for e in events("mixed-move"):
        before=[j for j in combined if j["t"]<=e["t"] and j["step"]==e["step"] and j["branch_order"]=="D"]
        confirmed=prior(e["t"])
        if not before or not confirmed:
            raise ValueError("Missing certified deferral")
        proposal=before[-1]
        if (not proposal["proof"]["D"]["admitted"] or not proposal["against_reference"]["accepted"]
                or not set(e["items"])<=offers(e["t"]) or e["digest"] not in confirmed[-1]["image_sha256"]):
            raise ValueError("Unverified prior source, gain or permission")
        next_call=next((x for x in replies if x["dispatched_monotonic_seconds"]>=e["t"]),None)
        arrived=next((x for x in physical if x["kind"]=="move" and x["start"]>=e["t"]),None)
        paired=next((x for x in events("mixed-return") if x["step"]==e["step"]+1),None)
        if paired and paired["complete"]:
            if (not next_call or not arrived or not arrived["ok"] or
                    arrived["end"]>next_call["dispatched_monotonic_seconds"]
                    or len(next_call["image_sha256"])!=2 or next_call["image_sha256"][0]!=e["digest"]):
                raise ValueError("No physical two-source handoff")
            actions.append("joint-after-move")
        else:
            actions.append("joint-unfulfilled")
    for e in moves:
        gs=[g for g in gate if g["t"]<e["t"] and g["selected"]=="release" and g["step"]==e["step"]]
        src=prior(e["t"])
        if len(gs)!=1 or not src or not set(e["fields"])<=offers(src[-1]["dispatched_monotonic_seconds"]):
            raise ValueError("Activation not based on an older offer")
        if not gs[0]["proof"] or not gs[0]["proposed"]["gates"]:
            raise ValueError("Missing post-receipt witness")
        source={r.get("object_id"):(r.get("facts") or {}).get("visible")
                for r in (src[-1].get("output") or {}).get("records",[])}
        if any(source.get(name) is not val for name,val in gs[0]["proposed"]["gates"]):
            raise ValueError("Stale gate")
        act=next((a for a in physical if a["kind"]=="move" and a["start"]>=e["t"]),None)
        if act and not any(e["t"]<=r["dispatched_monotonic_seconds"]<act["start"] for r in replies):
            actions.append("release")
    approved=any(p.get("admitted") for d in choices for k,p in d["proof"].items() if k not in ("wait","W"))
    delivery=len(grade["early_delivered"])
    delivered_sources=[digest(robot/(key+".jpg")) for key in grade["early_delivered"]]
    if actual and delivery and not set(delivered_sources)<={e["sha256"] for e in events("pending-capture")}:
        raise ValueError("Missing provenance of adopted early exposure")
    local=summary.get("local_decision_ms")
    receipt=summary.get("receipt_ms")
    return dict(engaged=summary.get("enabled",False),registered=bool(offers(float("inf"))),
        candidate=bool(combined or gate or any(c["tail"] for c in choices)),
        admitted=bool(approved or any(g.get("proof") for g in gate) or
                      any(c["proof"].get("D",{}).get("admitted") for c in combined)),
        priced=any("gain_s" in z for c in choices+gate+combined for z in c["scores"].values()),
        changed=bool(actions),adopted=delivery,actions=actions,strict=grade["strict"],
        handoff=bool(actions and grade["strict"]),decisions=local,receipts=receipt,
        receipt_observed=receipt is not None,extra=events("pending-timer")!=[],
        setup=summary.get("setup_ms"),orders=(["D"] if events("mixed-move") else [])+
                  [d["branch_order"] for d in choices if "branch_order" in d],
        work_chars=sum(len(str(r["output"].get("work",[]))) for r in replies if "work" in (r.get("output") or {})))

def multi_source_count(sends):
    """Count replies binding *new* Boolean reports to at least two inputs.
    Keep natural combinations by every controller, including failed cases.
    """
    seen=set()
    count=0
    for r in sends:
        old=set(seen)
        data=r["input"]
        attached={v["image_id"] for v in data.get("recent_images",[])}
        attached.add(data.get("current_image_id"))
        output=r.get("output") or {}
        photos=set()
        for row in (output.get("records") or [])+((output.get("report") or {}).get("records") or []):
            key=row.get("object_id")
            source=row.get("evidence_image_id")
            if (key and key not in old and source and source in attached and
                    type((row.get("facts") or {}).get("visible")) is bool):
                photos.add(source)
                seen.add(key)
        count+=int(len(photos)>1)
    return count


def decompose(table):
    """Elapsed difference for successful pairs, including all paid setup.
    Keep the capped difference and failure flags even on non-successes.
    Negative numbers mean additional time consumed by the intervention.
    """
    result=[]
    for row in table:
        if row["method"]!="flexed" or row["status"]!="sealed":
            continue
        for base in table:
            if (base["method"]=="flexed" or base["status"]!="sealed"
                    or (base["block"],base["case"])!=(row["block"],row["case"])):
                continue
            diff=lambda k:base[k]-row[k]
            passed=row["strict"] and base["strict"]
            record=dict(block=row["block"],case=row["case"],baseline=base["method"],
                base_ok=base["strict"],flex_ok=row["strict"],capped_delta=diff("capped_s"),
                calls_saved=diff("calls"),wait_delta=diff("wait_s"),strict_pair=passed)
            if passed:
                parts=dict(preparation=diff("setup_s"),model_service=diff("service_s"),
                    physical=diff("physical_s"),overlap=-diff("overlap_s"),residual=diff("other_s"))
                if not isclose(sum(parts.values()),diff("elapsed_s"),abs_tol=1e-6):
                    raise ValueError("Timing decomposition does not add up")
                record.update(parts=parts,elapsed_delta=diff("elapsed_s"),
                              same_six_second_service_delta=diff("same_route_6s"))
            result.append(record)
    return result


def cost_validation(root):
    """Compare two *frozen* motion predictors on every next observed turn.
    No post-decision duration, class label or scene identifier can enter
    a prediction. Direct measurements and repeated-seen pictures are not
    independent evidence of transfer to unseen environments.
    """
    reg=read(root/"registration.json")
    cfg=reg["config"]
    if not cfg["policy"].get("context_costs"):
        return {}
    history=read(cfg["history"])
    if digest(Path(cfg["history"]))!=reg["files"][cfg["history"]]:
        raise ValueError("Temporal profile drift")
    measurements=[]
    for name,m in reg["arm_order"]:
        ep=root/name/m
        if not (ep/"grade.json").exists():
            continue
        robot=ep/"private/robot"
        if not (robot/"onboard_0001.jpg").exists():
            continue
        first=digest(robot/"onboard_0001.jpg")
        local=history.get("view_costs",{}).get(first,{})
        at=read(ep/"result.json")["anchor"]
        seen={"正面"}
        for act in lines(robot/"physical.jsonl"):
            if act["kind"]!="move":
                continue
            a,b=(where(act[k],at) for k in ("before","after"))
            if not a or not b or not act["ok"] or a==b:
                measurements.append(dict(case=name,method=m,supported=False,reason="invalid-or-no-op"))
                continue
            global_samples=history["motions"].get(a+b,[])
            sub=local.get("revisits" if b in seen else "moves",{}).get(a+b,[])
            seen.add(b)
            if not global_samples:
                measurements.append(dict(case=name,method=m,supported=False,reason="unseen-leg"))
                continue
            use=len(sub)>=cfg["policy"]["min_motion"]
            g=median(global_samples)
            p=median(sub) if use else g
            t=act["end"]-act["start"]
            measurements.append(dict(case=name,method=m,leg=a+b,supported=True,used_context=use,
                                 pooled_s=g,context_s=p,actual_s=t))
    observed=[v for v in measurements if v["supported"]]
    mae={key:sum(abs(v[key]-v["actual_s"]) for v in observed)/len(observed)
         for key in ("pooled_s","context_s")} if observed else {}
    return dict(rows=measurements,usable=len(observed),total=len(measurements),mae=mae)


def event_report(blocks,out):
    out.mkdir(parents=True,exist_ok=False)
    table=[]
    reports={}
    for root in blocks:
        reg=read(root/"registration.json")
        cfg=reg["config"]
        block=cfg["id"]
        if block in reports:
            raise ValueError("Repeated study")
        report=reports[block]={}
        for name,m in reg["arm_order"]:
            ep=root/name/m
            row=dict(block=block,case=name,method=m)
            table.append(row)
            if not (ep/"grade.json").exists():
                row["status"]="unsettled" if (ep/"start.json").exists() else "not-started"
                continue
            g=read(ep/"grade.json")
            case=next(c for c in cfg["cases"] if c["id"]==name)
            if g!=score(ep,case,cfg):
                raise ValueError("Sealed grade mismatch")
            row.update({k:g[k] for k in FIELDS if k in g})
            sends=lines(ep/"private/robot/model_calls.jsonl")
            setup=sum(sum(q.get("preparation_seconds",{}).values()) for q in sends)
            remainder=g["elapsed_s"]-g["physical_s"]-g["wait_s"]-setup
            # Keep pre-send preparation visible and charge it to the real route.
            # These entries may overlap physical work for streaming controllers.
            row.update(status="sealed",early_cited=len(g["early_delivered"]),setup_s=setup,other_s=remainder,
                       multi_source_calls=multi_source_count(sends),
                       same_route_6s=fixed_order(ep,6.) if g["strict"] else None,
                       error_categories="|".join(sorted({e.partition(":")[0] for e in g["errors"]})))
            if m not in ("common","flexed"):
                continue
            item=local_events(ep,g)
            report.setdefault(m,{})[name]=item
            row.update(intervention="|".join(item["actions"]) or "none",
                       controller_init_ms=item["setup"],joint_order="|".join(item["orders"]),
                       local_decision_ms=sum(item["decisions"]) if item["decisions"] is not None else None,
                       receipt_ms=sum(item["receipts"]) if item["receipts"] is not None else None)
        for m in ("flexed","common"):
            items=list(report.get(m,{}).values())
            if not items:
                continue
            counts={k:sum(bool(r[k]) for r in items) for k in (
                    "engaged","registered","candidate","admitted","priced","changed","handoff","adopted","strict")}
            costs={k:stats([v for r in items for v in (r[k] or [])]) for k in ("decisions","receipts")}
            report[m+"_counts"]=dict(counts,n=len(items),**costs)
            print(block,m,len(items),*[counts[k] for k in ("registered","candidate","admitted","changed","handoff","adopted")])
    with (out/"episodes.csv").open("x",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,fieldnames=FIELDS,lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k:round(v,5) if type(v) is float else v for k,v in row.items()})
    write(out/"opportunities.json",reports)
    write(out/"decomposition.json",decompose(table))
    write(out/"motion-forecast.json",{root.name:cost_validation(root) for root in blocks})
    return table,reports

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roots",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    event_report(args.roots,args.out)
