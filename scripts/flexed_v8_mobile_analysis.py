"""Retain all dispatched moving missions. Separate clocks from causal claims."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean,median
from math import isfinite
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.schedule import metrics
from scripts.flexed_v8_diagnostics import write

BASE=Path("outputs/flexed-v8")
STANDARD=(3.5,6.,9.)


def clock_data(folder):
    calls=lines(folder/"private/robot/model_calls.jsonl")
    jobs=[(r["dispatched_monotonic_seconds"],r["return_monotonic_seconds"],"model",i)
          for i,r in enumerate(calls,1) if "dispatched_monotonic_seconds" in r]
    actions=[]
    opened=None
    for event in lines(folder/"private/flight/flight.jsonl"):
        typ=event["event"]
        if typ in ("move_start","camera_start"):
            if opened is not None:
                raise ValueError("Concurrent actions")
            opened=event
        if typ in ("move_end","move_failure","camera_end"):
            if opened is None or opened["key"]!=event["key"]:
                raise ValueError("Orphaned action")
            actions.append((opened["t"],event["t"],"photo" if typ=="camera_end" else "move",event["key"]))
            opened=None
    return jobs,actions,opened


def overlap_at(jobs,actions,method,seconds=None):
    """Fixed-trace sensitivity. A new, equal service time is not an observed run.

    Keep committed work for each overlap episode. Move onset depends on
    the measured planning-stream fraction in TypeFly, absolute check delay
    otherwise. Do not add new actions after an old service would have ended.
    """
    shared=0.
    for a,b,_,_ in jobs:
        span=b-a if seconds is None else seconds
        active=[(s,e) for s,e,*_ in actions if s<b and e>a]
        if not active:
            continue
        if any(s<a-1e-6 for s,e in active):
            raise ValueError("Unsupported service launched during motion")
        onset=max(0.,active[0][0]-a)
        shift=onset*(span/(b-a)-1.) if method=="typefly" else 0.
        shared+=sum(max(0.,min(a+span,end+shift)-max(a,start+shift)) for start,end in active)
    return shared


def audit(folder,cfg):
    from research.flexed_v8.mobile_referee import score
    from scripts.flexed_v8_report import check_attempts
    reg=folder.parent/"registration.json"
    if read(folder/"start.json")["registration"]!=digest(reg):
        raise ValueError("Registration changed")
    for path,expected in read(folder/"digests.json").items():
        if digest(folder/path)!=expected:
            raise ValueError("Sealed file changed")
    g=read(folder/"grade.json")
    if g!=score(folder,cfg):
        raise ValueError("Grade changed after sealing")
    calls=lines(folder/"private/robot/model_calls.jsonl")
    sends=lines(folder/"private/robot/sends.jsonl")
    if calls and len(calls)==len(sends):
        check_attempts(sends,calls,cfg["per_arm"])
    jobs,body,open_action=clock_data(folder)
    measured=metrics(jobs+body)
    if any(abs(measured[k]-g[k])>1e-5 for k in measured):
        raise ValueError("Clock reconstruction differs")
    if abs(overlap_at(jobs,body,g["method"])-g["overlap_s"])>.001:
        raise ValueError("Intersection mismatch")
    gross=g["elapsed_s"]-g["service_s"]+g["overlap_s"]
    other=gross-g["physical_s"]
    if other<-.001 or (open_action and g["strict"]):
        raise ValueError("Inconsistent time partition")
    clocks={str(t):min(cfg["deadline"],gross+t*len(jobs)-overlap_at(jobs,body,g["method"],t))
            if g["strict"] else cfg["deadline"] for t in STANDARD}
    records=lines(folder/"private/robot/scheduler.jsonl")
    actions=lines(folder/"private/flight/flight.jsonl")
    # Preserve the frozen referee measure and include later order checks
    # in the analysis without changing the signed grade or elapsed time.
    extra=sum(r["compute_s"] for r in records if r["event"] in ("released-order","remaining-order","remaining-order-check","packet-stage-choice","deferred-leg-choice","attached-scan","return-join-check","landed-order","sweep-pause","sweep-rejoin-denied","detail-route-declined","detail-route-check","common-route-choice"))
    native_stops=sum(r["event"]=="native_stop" for r in actions)
    recovered=sum(r["event"]=="measured_hover" for r in actions)
    roles=[]
    for i,r in enumerate(calls,1):
        result=r.get("output") or {}
        a=result.get("action") or {}
        name=a.get("type") or ("program" if "program" in result else "tree" if "xml" in result else
                                  "read" if "question_photos" in r["input"] else "other")
        roles.append(dict(index=i,role=name,n=len(r["image_sha256"]),
                          seconds=r.get("wall_seconds"),accepted=next((v["accepted"] for v in records
                              if v["event"]=="receipt" and v["call"]==i),[])))
    return dict(group=cfg["id"],method=g["method"],passed=g["strict"],elapsed_s=g["elapsed_s"],
        restricted_s=g["restricted_s"],cap_s=cfg["deadline"],dispatched=g["sends"],service_s=g["service_s"],
        wait_s=g["wait_s"],overlap_s=g["overlap_s"],body_s=g["physical_s"],flight_s=g["movement_s"],
        shutter_s=g["physical_s"]-g["movement_s"],other_s=other,shots=g["shots"],
        delivered=g["delivered"],required=g["required"],returned=g["return_home"],early=g["advances"],
        deferred=g["postponements"],adopted=len(g["adopted"]),
        photographed_while_waiting=sum(e["exposure_before_return"] for e in g["adopted"]),
        decision_ms=1000*(g["compute_s"]+extra),native_stops=native_stops,recovered=recovered,
        serial_same_trace_s=g["elapsed_s"]+g["overlap_s"] if g["strict"] else cfg["deadline"],
        fixed_3_5s=clocks["3.5"],fixed_6s=clocks["6.0"],fixed_9s=clocks["9.0"],
        errors="|".join(g["failures"]),route=" ".join("R" if v.startswith("home-leg-") else v for v in g["route"]),
        jobs=roles,choices=[r for r in records if r["event"]=="selection"])


def compare(rows):
    pairs=[]
    for group in sorted({r["group"] for r in rows}):
        local={r["method"]:r for r in rows if r["group"]==group}
        new=local.get("flexed")
        if not new:
            continue
        for method,ref in local.items():
            if method=="flexed":
                continue
            saved={k:ref[k]-new[k] for k in ("restricted_s","service_s","overlap_s","body_s","other_s","wait_s","dispatched")}
            savings={k:1-new[k]/ref[k] for k in ("restricted_s","fixed_3_5s","fixed_6s","fixed_9s")}
            both=new["passed"] and ref["passed"]
            if both and abs(saved["service_s"]+saved["body_s"]+saved["other_s"]-saved["overlap_s"]
                            -saved["restricted_s"])>.001:
                raise ValueError("Pair decomposition differs")
            pairs.append(dict(group=group,reference=method,both_passed=both,
                              restricted_delta_s=saved['restricted_s'],fraction=savings if both else {},
                              decomposition=saved if both else None))
    return pairs


def safe_table(rows):
    for r in rows:
        yield {k:round(v,6) if type(v) is float else v for k,v in r.items() if k not in ("jobs","choices")}


def check_csv(path):
    """Public identity checks, requiring no photos, accounts or private histories."""
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    existing=set()
    for r in rows:
        key=r["group"],r["method"]
        if key in existing:
            raise ValueError("Duplicate position")
        existing.add(key)
        get=lambda name:float(r[name])
        clocks=[k for k in r if k.endswith("_s") or k in ("decision_ms","dispatched")]
        if (r["passed"] not in ("True","False") or not all(isfinite(get(k)) and get(k)>=0 for k in clocks) or
            abs(get("restricted_s")-(get("elapsed_s") if r["passed"]=="True" else get("cap_s")))>.00001 or
            abs(get("service_s")-get("wait_s")-get("overlap_s"))>.00001 or
            abs(get("elapsed_s")-get("wait_s")-get("body_s")-get("other_s"))>.00001 or
            abs(get("body_s")-get("flight_s")-get("shutter_s"))>.00001 or
            not 0<=get("photographed_while_waiting")<=get("adopted")<=get("early") or
            (r["passed"]=="True" and (r["errors"] or r["returned"]!="True" or r["required"]!=r["delivered"]))):
            raise ValueError("Invalid fields "+str(key))
    print("Sealed",len(rows),"pass",sum(r["passed"]=="True" for r in rows),
          "dispatches",sum(int(r["dispatched"]) for r in rows))
    return rows


def paired_history(rows,counts):
    """Public paired accounting, separated by row length and arm availability.

    An incomplete group never creates a synthetic opposing failure. A failed
    member retains its whole cap in the all-attempt summaries. Conditional
    speed and its clock sensitivity use explicitly smaller paired denominators.
    """
    groups={}
    for r in rows:
        group=r["group"]
        if group not in counts:
            raise ValueError("Unknown group "+group)
        if r["method"] in groups.setdefault(group,{}):
            raise ValueError("Duplicate trial")
        groups[group][r["method"]]=r
    tables=[]
    for length in sorted(set(counts.values())):
        same=[local for group,local in groups.items() if counts[group]==length and "flexed" in local]
        for ref in ("original","common","typefly","srdrone","prefetch","without-history","without-merge","without-transit","without-detail-merge","without-sweep","without-variable","early-group","without-ordered","without-released-order","nearest-release",
                    "stationary-first","priority-first"):
            pairs=[(d["flexed"],d[ref]) for d in same if ref in d]
            if not pairs:
                continue
            good=lambda q:q["passed"]=="True"
            both=[(a,b) for a,b in pairs if good(a) and good(b)]
            total=lambda rows,key:sum(float(q[key]) for q in rows)
            entry=dict(count=length,method=ref,matched=len(pairs),groups=[a["group"] for a,b in pairs],
                flexed_only=sum(good(a) and not good(b) for a,b in pairs),
                reference_only=sum(good(b) and not good(a) for a,b in pairs),
                neither=sum(not good(a) and not good(b) for a,b in pairs),
                both=len(both),all_slots={})
            for index,name in enumerate(("flexed","reference")):
                obs=[p[index] for p in pairs]
                entry["all_slots"][name]=dict(success=sum(map(good,obs)),
                    mean_restricted_s=total(obs,"restricted_s")/len(pairs),calls=total(obs,"dispatched"),
                    mean_wait_s=total(obs,"wait_s")/len(pairs))
            # Exact decomposition of the registered cost, with no
            # imputation of a successful continuation after a timeout.
            blocks={}
            for left,right,label in ((True,True,"both"),(True,False,"flexed_only"),
                                     (False,True,"reference_only"),(False,False,"neither")):
                part=[(a,b) for a,b in pairs if good(a)==left and good(b)==right]
                blocks[label]=dict(groups=[a["group"] for a,b in part],
                    sum_saved_s=sum(float(b["restricted_s"])-float(a["restricted_s"]) for a,b in part))
            net=sum(v["sum_saved_s"] for v in blocks.values())
            arm=entry["all_slots"]
            if abs(net/len(pairs)-arm["reference"]["mean_restricted_s"]+arm["flexed"]["mean_restricted_s"])>1.e-6:
                raise ValueError("Unbalanced cost decomposition")
            entry["restricted"]=dict(parts=blocks,sum_saved_s=net,mean_saved_s=net/len(pairs))
            if both:
                gains=[1-float(a["elapsed_s"])/float(b["elapsed_s"]) for a,b in both]
                delta=[float(b["elapsed_s"])-float(a["elapsed_s"]) for a,b in both]
                stats=dict(complete_groups=[a["group"] for a,b in both],
                     signs=[sum(t>.001 for t in delta),sum(abs(t)<=.001 for t in delta),sum(t<-.001 for t in delta)],
                     at_least_twenty=sum(t>=.2-1e-9 for t in gains),median_ratio_saved=median(gains),
                     range_ratio_saved=[min(gains),max(gains)],mean_seconds_saved=mean(delta))
                for key in ("elapsed_s","wait_s","dispatched","fixed_3_5s","fixed_6s","fixed_9s"):
                    stats[key]=[total([p[i] for p in both],key)/len(both) for i in (0,1)]
                stats["ratio_of_elapsed_sums"]=1-stats["elapsed_s"][0]/stats["elapsed_s"][1]
                entry["conditional"]=stats
            tables.append(entry)
    return tables


def common_cohort(rows,counts):
    """All four methods on exactly the same tasks. Never impute a missing arm."""
    methods=("original","srdrone","typefly","flexed")
    blocks={g:{} for g in counts}
    for r in rows:
        g,k=r["group"],r["method"]
        if g not in blocks or k in blocks[g]:
            raise ValueError("Unknown or duplicate task")
        blocks[g][k]=r
    missing={g:[k for k in methods if k not in b] for g,b in blocks.items()}
    paired=sorted(g for g,v in missing.items() if not v)
    for g in paired:
        if len({float(blocks[g][k]["cap_s"]) for k in methods})!=1:
            raise ValueError("Mismatched time budgets")
    passed=lambda g,k:blocks[g][k]["passed"]=="True"
    joint=[g for g in paired if all(passed(g,k) for k in methods)]
    def table(groups):
        out={}
        for k in methods:
            if not groups:
                continue
            values=[blocks[g][k] for g in groups]
            fields=("restricted_s","elapsed_s","wait_s","service_s","body_s","overlap_s","dispatched")
            out[k]=dict(complete=sum(passed(g,k) for g in groups),
                        failed=[g for g in groups if not passed(g,k)],
                        means={f:mean(float(v[f]) for v in values) for f in fields})
        return dict(groups=groups,methods=out)
    return dict(all_attempts=table(paired),all_succeeded=table(joint),
                missing={g:v for g,v in missing.items() if v},
                sizes={n:sum(counts[g]==n for g in paired) for n in sorted(set(counts.values()))},
                scope="Counts retain every attempted outcome in a matched block. "
                      "Elapsed, service and wait on a failure end at interruption. "
                      "Only restricted time uses the full failure cap. Joint success is conditional.")


def public_summary(path,rows):
    """Public history, no access to images, model outputs or expected results."""
    cfgs={}
    for group in sorted({r["group"] for r in rows}):
        if len(group)!=9 or not group.startswith("row-dev") or not group[-2:].isdigit():
            raise ValueError("Invalid group")
        cfg=read(Path("config/flexed_v8_mobile_"+group[-2:]+".json"))
        data=[r for r in rows if r["group"]==group]
        if (cfg["id"]!=group or [r["method"] for r in data]!=cfg["order"][:len(data)] or
                any(float(r["cap_s"])!=cfg["deadline"] or int(r["dispatched"])>cfg["per_arm"] for r in data)
                or sum(int(r["dispatched"]) for r in data)>cfg["max_sends"]):
            raise ValueError("Unregistered positions or budget mismatch")
        cfgs[group]=cfg
    counts={g:v["count"] for g,v in cfgs.items()}
    active=[r for r in rows if r["method"]=="flexed"]
    return dict(csv=digest(path),matched=paired_history(rows,counts),started=len(rows),
                four_way=common_cohort(rows,counts),
                unstarted=sum(len(v["order"]) for v in cfgs.values())-len(rows),
                passed=sum(r["passed"]=="True" for r in rows),
                sends=sum(int(r["dispatched"]) for r in rows),
                flexed=dict(started=len(active),success=sum(r["passed"]=="True" for r in active),
                    adopted_on_success=sum(int(r["adopted"]) for r in active if r["passed"]=="True"),
                    complete_exposures_in_wait=sum(int(r["photographed_while_waiting"]) for r in active if r["passed"]=="True"),
                    decisions_ms=[float(r["decision_ms"]) for r in active]),
                scope="Changing development versions. No formal effect estimate. First element of a time pair is FlexED.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("groups",nargs="*")
    ap.add_argument("--out",type=Path)
    ap.add_argument("--public-check",type=Path)
    args=ap.parse_args()
    if args.public_check:
        rows=check_csv(args.public_check)
        public=public_summary(args.public_check,rows)
        if args.out:
            write(args.out,public)
        for key in ("all_attempts","all_succeeded"):
            part=public["four_way"][key]
            print(key,len(part["groups"]),"method / passes / mean capped s / observed wait s / calls")
            for arm,report in part["methods"].items():
                print(arm,report["complete"],*(round(report["means"][k],3)
                          for k in ("restricted_s","wait_s","dispatched")))
        print("Size / control / matched / both, flexed-only, reference-only, neither / conditional win-tie-loss / median saved %")
        for pair in public["matched"]:
            info=pair.get("conditional")
            print(pair["count"],pair["method"],pair["matched"],
                [pair[k] for k in ("both","flexed_only","reference_only","neither")],
                info["signs"] if info else "-",round(100*info["median_ratio_saved"],2) if info else "-")
        return
    if not args.groups or not args.out:
        ap.error("Need development groups and a fresh output directory")
    rows=[]
    pending=[]
    for name in args.groups:
        root=BASE/name
        cfg=read(root/"registration.json")["config"]
        for arm in cfg["order"]:
            episode=root/arm
            if not episode.exists():
                pending.append((name,arm))
                continue
            rows.append(audit(episode,cfg))
        if sum(r["dispatched"] for r in rows if r["group"]==name)>cfg["max_sends"]:
            raise ValueError("Batch cap exceeded")
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    result=compare(rows)
    write(out/"audit.json",dict(rows=rows,not_started=pending,comparisons=result,
        interpretation="Observed trajectories. Equal service clocks hold the route and outputs fixed. Never an independent trial."))
    public=list(safe_table(rows))
    with (out/"metrics.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(public[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(public)
    check_csv(out/"metrics.csv")
    for q in result:
        print(q["group"],q["reference"],q["both_passed"],
              {k:round(v*100,2) for k,v in q["fraction"].items()})


if __name__=="__main__":
    main()
