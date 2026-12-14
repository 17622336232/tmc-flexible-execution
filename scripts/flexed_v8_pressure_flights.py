"""Strictly separate pressure tasks from ordinary development comparisons.

The optional prior contains prior conditions at dispatch, interval lengths
and response classes. No actual target labels or grading inputs are used.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import combinations
from math import isfinite
import csv
import io

from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import audit,BASE
from scripts.flexed_v8_mobile_clocks import model,transfer
from scripts.flexed_v8_mobile_integrity import timing_and_adoption
from scripts.flexed_v8_report import check_attempts


def records(groups):
    if len(set(groups))!=len(groups):
        raise ValueError("Repeated workload")
    for label in groups:
        root=BASE/label
        reg=root/"registration.json"
        cfg=read(reg)["config"]
        if (not label.startswith("row-pressure") or cfg["id"]!=label or cfg["study"]!="development"
                or cfg["count"]!=6 or cfg["effort"]!="medium" or cfg["model"]!="gpt-6.1-terra"):
            raise ValueError("Not a registered development workload")
        for method in cfg["order"]:
            folder=root/method
            if (not (folder/"digests.json").exists() or
                    read(folder/"start.json")["registration"]!=digest(reg)):
                raise ValueError("Do not select from unfinished workloads")
            yield folder,cfg


def pairs(ep,cfg):
    """Eligible jobs fixed by their dispatch state, not by later delivery."""
    refs=read(ep/"digests.json")
    root=ep/"private/robot"
    def checked(path):
        if digest(path)!=refs[str(path.relative_to(ep))]:
            raise ValueError("Unsealed service evidence")
        return path
    calls=lines(checked(root/"model_calls.jsonl"))
    sends=lines(checked(root/"sends.jsonl"))
    check_attempts(sends,calls,cfg["per_arm"])
    if not any(e["input"].get("pending_details") for e in calls):
        return []
    journal=lines(checked(root/"scheduler.jsonl"))
    rows=[]
    before={r["call"]:r for r in journal if r["event"]=="receipt"}
    for i,r in enumerate(calls,1):
        data=r["input"]
        fields=data.get("pending_details")
        if not fields:
            continue
        code=(r.get("error") or {}).get("code")
        if code not in (None,"timeout","network_error"):
            raise ValueError("No calibration on a service-access failure")
        pick,=[e for e in journal if (e["event"]=="detail-choice" or
                e["event"]=="attached-scan" and e.get("why")=="bound") and e["step"]==i]
        if pick["event"]=="attached-scan":
            if (not cfg["policy"].get("bind_attached_pair") or pick["pair"]!=fields
                    or pick["proof"].get("repairs")!=3 or pick["proof"].get("sends")!=5):
                raise ValueError("Unapproved existing-photo pair")
            pending=[pick["target"],pick["at"]]
            selected="combine"
        else:
            pending=pick["pending"]
            if pick["why"]=="reassigned-pair":
                evidence,=[x for x in journal if x["event"]=="detail-partner-change" and x["step"]==i]
                if (evidence["previous"]!=pending[1] or evidence["selected"] not in pending[2:]
                        or evidence["selected"]!=pick["target"] or evidence["origin"]!=pending[0]
                        or evidence["t"]>pick["t"]):
                    raise ValueError("No explicit partner change")
                pending=[pending[0],pick["target"]]+[k for k in pending[1:] if k!=pick["target"]]
                if [k for packet in pick["proof"]["packets"] for k in packet]!=pending:
                    raise ValueError("Inconsistent outstanding fields")
            selected=pick["selected"]
        if (len(fields)!=2 or len(r["image_sha256"])!=3 or not pick["proof"]["ok"]
                or selected!="combine" or len(set(pending))!=len(pending)
                or pending[:2]!=[f["station"] for f in fields]
                or {f["field"] for f in fields}!={"asset_id"}
                or set(before[i-1]["remaining"])!=set(pending)
                or any(not k.startswith("D") for k in pending)
                or before[i-1]["t"]>pick["t"] or pick["t"]>r["dispatched_monotonic_seconds"]):
            raise ValueError("Unverified pair or missing prerequisites")
        for f,h in zip(fields,r["image_sha256"][1:]):
            meta=read(checked(root/(f["image_id"]+".json")))
            jpg=checked(root/(f["image_id"]+".jpg"))
            if (digest(jpg)!=h or meta["sha256"]!=h or meta["key"]!=f["station"]
                    or meta["received"]>r["dispatched_monotonic_seconds"]):
                raise ValueError("Mismatched attachment")
            if not any(j<i and receipt["t"]<=meta["camera_begin"] and f["object_id"] in receipt["accepted"]
                    and any(row.get("object_id")==f["object_id"] and row.get("facts",{}).get("cracked") is True
                            for row in (calls[j-1].get("output") or {}).get("records",[]))
                    for j,receipt in before.items()):
                raise ValueError("No positive receipt before camera action")
        result=r.get("output") or {}
        confirmed=not code and all(f["station"] in before.get(i,{}).get("accepted",[]) and any(
                answer.get("object_id")==f["object_id"] and answer.get("evidence_image_id")==f["image_id"]
                and isinstance(answer.get("facts",{}).get("asset_id"),str)
                and answer["facts"]["asset_id"].strip()
                for answer in result.get("records",[])) for f in fields)
        action=result.get("action") or {}
        follow=(len(pending)>2 and action.get("type")=="move" and
                action.get("goal")==pending[2] and not result.get("report"))
        delta=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
        if not isfinite(delta) or delta<=0:
            raise ValueError("Invalid clock")
        rows.append(dict(group=cfg["id"],block=cfg["id"]+"/"+ep.name,call=i,duration=delta,
                        terminal=len(pending)==2,status=code or ("continues" if confirmed and follow
                        else "terminal" if confirmed and len(pending)==2 else "restore"),bound=bool(confirmed)))
    return rows


def prior(groups,initial):
    history=read(initial)
    if history.get("nonterminal_id_clocks"):
        raise ValueError("Use a fresh initial profile")
    history["sources"][str(initial)]=digest(initial)
    data=[]
    for ep,cfg in records(groups):
        for f in (ep.parent/"registration.json",ep/"digests.json"):
            history["sources"][str(f)]=digest(f)
        data.extend(r for r in pairs(ep,cfg) if not r["terminal"])
    history["nonterminal_id_clocks"]=data
    history["scope"]+=" Only nonterminal ID timing, attachment/return class and grouped provenance from pressure trials. Never transfer pressure frequencies to ordinary worlds."
    return history


def paired_clocks(a,b):
    """If grouped judgments differ, no timing claim by splitting a packet."""
    if a.get("reason") or b.get("reason"):
        return dict(available=False,why="not-both-passed")
    if (tuple(a["roles"].values())!=tuple(b["roles"].values())
            or set(a["durations"])!=set(b["durations"]) or
            [x[2:] for x in a["action"]]!=[x[2:] for x in b["action"]]):
        return dict(available=False,why="path-or-grouping")
    clocks={}
    for arm in (a,b):
        source=arm["durations"]
        x,y=(transfer(t,source) for t in (a,b))
        clocks[arm["name"]]=dict(first=x["seconds"],second=y["seconds"],delta=x["seconds"]-y["seconds"],
                                  capped=x["capped"] or y["capped"])
    return dict(available=True,by_service=clocks,extra_s=[a["extra_s"],b["extra_s"]])


def summary(groups):
    data=[]
    for label in groups:
        rows=[]
        models=[]
        for ep,cfg in records([label]):
            check=audit(ep,cfg)
            stats=timing_and_adoption(ep,cfg,read(ep/"grade.json"))
            details=pairs(ep,cfg)
            row={k:check[k] for k in ("group","method","passed","elapsed_s","restricted_s","service_s",
                "wait_s","overlap_s","body_s","flight_s","shutter_s","other_s","dispatched","delivered",
                "required","decision_ms","errors","route")}
            row.update(id_pairs=len(details),pending_more=sum(not q["terminal"] for q in details),
                       paired_adopted=sum(v["both_delivered"] for v in stats["detail_pairs"]),
                       before_read_complete=sum(v["delivered"] for v in stats["id_legs"]),
                       useful_motion_s=stats["adopted_id_leg_overlap_s"],
                       restored=sum(v["reverted"] for v in stats["id_legs"]))
            rows.append(row)
            models.append(model(ep,cfg))
        diffs=[dict(first=a["name"],second=b["name"],**paired_clocks(a,b)) for a,b in combinations(models,2)]
        data.append(dict(group=label,arms=rows,comparisons=diffs))
    return data


def public_table(series):
    rows=[row for group in series for row in group["arms"]]
    output=io.StringIO()
    writer=csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:round(v,6) if type(v) is float else v for k,v in row.items()})
    return output.getvalue()


def check_csv(path,*,config=Path("config")):
    """Check the public pressure table without any receipts or simulator.

    The ordering, deadline, question count and number of required items
    come from the corresponding registration. This verifies arithmetic
    and completeness, not evidence quality or individual grant decisions.
    """
    with path.open(encoding="utf-8",newline="") as stream:
        table=csv.DictReader(stream)
        rows=list(table)
    keys=("group method passed elapsed_s restricted_s service_s wait_s overlap_s body_s "
          "flight_s shutter_s other_s dispatched delivered required decision_ms errors route "
          "id_pairs pending_more paired_adopted before_read_complete useful_motion_s restored").split()
    if not rows or table.fieldnames!=keys:
        raise ValueError("Unknown pressure table")
    counts=("dispatched","delivered","required","id_pairs","pending_more","paired_adopted",
            "before_read_complete","restored")
    offset=0
    totals=[]
    for i in range(1,len(rows)+1):
        if offset==len(rows):
            break
        label="row-pressure%02d"%i
        cfg=read(config/("flexed_v8_pressure_%02d.json"%i))
        chosen=cfg["order"]
        group=rows[offset:offset+len(chosen)]
        if (not chosen or len(chosen)!=len(set(chosen)) or [r["method"] for r in group]!=chosen
                or cfg["study"]!="development" or cfg["id"]!=label or cfg["count"]!=6
                or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"):
            raise ValueError("Missing or reordered position in "+label)
        sent=0
        good=0
        for r in group:
            if (set(r)!=set(keys) or any(x is None for x in r.values()) or r["group"]!=label
                    or r["passed"] not in ("True","False") or not all(r[k].isdigit() for k in counts)):
                raise ValueError("Invalid position in "+label)
            valid=r["passed"]=="True"
            values={k:float(r[k]) for k in keys if k.endswith("_s") or k=="decision_ms"}
            values.update({k:int(r[k]) for k in counts})
            v=values
            tol=.00001
            if (not all(isfinite(x) and x>=0 for x in v.values())
                    or v["dispatched"]>cfg["per_arm"] or v["required"]!=6+cfg["calibration_cracks"]
                    or v["delivered"]>v["required"] or valid==bool(r["errors"])
                    or valid and (v["delivered"]!=v["required"] or r["route"].split()[-1:]!=["H"]
                                  or v["elapsed_s"]>cfg["deadline"] or not v["dispatched"])
                    or abs(v["restricted_s"]-(v["elapsed_s"] if valid else cfg["deadline"]))>tol
                    or abs(v["elapsed_s"]-v["wait_s"]-v["body_s"]-v["other_s"])>tol
                    or abs(v["body_s"]-v["flight_s"]-v["shutter_s"])>tol
                    or abs(v["service_s"]-v["wait_s"]-v["overlap_s"])>tol
                    or v["overlap_s"]>v["body_s"]+tol or v["useful_motion_s"]>v["overlap_s"]+tol
                    or v["id_pairs"]>v["dispatched"] or v["paired_adopted"]>v["id_pairs"]
                    or v["pending_more"]>v["id_pairs"] or v["before_read_complete"]>v["pending_more"]):
                raise ValueError("Inconsistent measurement in "+label+"/"+r["method"])
            good+=int(valid)
            sent+=v["dispatched"]
        if sent>cfg["max_sends"]:
            raise ValueError("Registration overrun in "+label)
        totals.append(dict(group=label,started=len(group),passed=good,dispatches=sent))
        offset+=len(group)
    return totals


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("groups",nargs="*")
    p.add_argument("--public-check",type=Path)
    p.add_argument("--prior",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--csv",type=Path)
    args=p.parse_args()
    if args.public_check:
        if args.groups or args.prior or args.out or args.csv:
            p.error("Public checks require only a table path")
        for row in check_csv(args.public_check):
            print(row["group"],row["passed"],"/",row["started"],row["dispatches"],"calls")
        raise SystemExit(0)
    if not args.groups or not args.out:
        p.error("Supply groups and --out")
    if args.out.exists() or (args.csv and args.csv.exists()):
        p.error("Existing evidence")
    if args.prior:
        if args.csv:
            p.error("No metrics when building the timing profile")
        output=prior(args.groups,args.prior)
        write(args.out,output)
        print(len(output["nonterminal_id_clocks"]),"historical nonterminal pairs")
    else:
        result=summary(args.groups)
        write(args.out,dict(results=result,scope="Separate stress calibration. All attempted trajectories. Matched clocks are hypothetical.",script=digest(Path(__file__))))
        if args.csv:
            args.csv.write_text(public_table(result))
        for r in result:
            print(r["group"],r["comparisons"])
