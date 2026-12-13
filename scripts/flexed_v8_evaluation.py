"""Closed-ended audit of causal boundaries and non-private episode metrics.

Requires archived receipts, never launches a simulation or a model. Different
implementations are described separately. Never turn a faster failure into
completion, nor a scheduled action into proof that evidence was used.
"""
import argparse
import csv
from pathlib import Path
from research.flexed_v8.referee import read,lines,score
from research.flexed_v8.history import stats,digest
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_attribution import fixed_order

FIELDS=("block","case","method","status","strict","elapsed_s","capped_s","wait_s","service_s",
        "overlap_s","physical_s","setup_s","other_s","calls","moves","photos","early_cited","intervention",
        "local_decision_ms","receipt_ms","same_route_6s","error_categories")

def local_events(folder,grade):
    robot=folder/"private/robot"
    trace=lines(robot/"flex.jsonl")
    events=lambda name:[e for e in trace if e["event"]==name]
    replies=lines(robot/"model_calls.jsonl")
    physical=lines(robot/"physical.jsonl")
    gate=events("release-decision")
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
    def offers(t):
        return {q[0] for r in prior(t) for q in (r.get("output") or {}).get("work",[]) or []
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
    approved=any(p.get("admitted") for d in choices for k,p in d["proof"].items() if k!="wait")
    delivery=len(grade["early_delivered"])
    delivered_sources=[digest(robot/(key+".jpg")) for key in grade["early_delivered"]]
    if actual and delivery and not set(delivered_sources)<={e["sha256"] for e in events("pending-capture")}:
        raise ValueError("Missing provenance of adopted early exposure")
    local=summary.get("local_decision_ms")
    receipt=summary.get("receipt_ms")
    return dict(engaged=summary.get("enabled",False),registered=bool(offers(float("inf"))),
        candidate=bool(gate or any(c["tail"] for c in choices)),admitted=bool(approved or any(g.get("proof") for g in gate)),
        priced=any("gain_s" in z for c in choices+gate for z in c["scores"].values()),
        changed=bool(actions),adopted=delivery,actions=actions,strict=grade["strict"],
        handoff=bool(actions and grade["strict"]),decisions=local,receipts=receipt,
        receipt_observed=receipt is not None,extra=events("pending-timer")!=[],
        work_chars=sum(len(str(r["output"].get("work",[]))) for r in replies if "work" in (r.get("output") or {})))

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
                       same_route_6s=fixed_order(ep,6.) if g["strict"] else None,
                       error_categories="|".join(sorted({e.partition(":")[0] for e in g["errors"]})))
            if m not in ("common","flexed"):
                continue
            item=local_events(ep,g)
            report.setdefault(m,{})[name]=item
            row.update(intervention="|".join(item["actions"]) or "none",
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
    return table,reports

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roots",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    event_report(args.roots,args.out)
