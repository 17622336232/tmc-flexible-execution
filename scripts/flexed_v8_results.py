"""Aggregate only sealed episode grades. Preserve versions, denominators and omissions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from research.flexed_v8.history import stats,digest
from research.flexed_v8.referee import read,lines,score
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_attribution import compare

METHODS=("original","common","typefly","srdrone","flexed")
COLS=("elapsed_s","capped_s","wait_s","service_s","calls","moves","photos","overlap_s")


def aggregate(rows):
    return dict(n=len(rows),strict=sum(r["strict"] for r in rows),
                **{k:mean(r[k] for r in rows) for k in COLS})


def native_identity(folder,cases):
    """First input is identical up to measured clocks. Every subsequent call
    must retain the upstream system text, even after a schedule change.
    """
    from experiments.flexible_execution.adapters.original_controller import upstream
    expected=sha256(upstream().SYSTEM.encode()).hexdigest()
    report={}
    for case in cases:
        item=case["id"]
        controls={}
        for method in case["order"]:
            path=folder/item/method/"private/robot/model_calls.jsonl"
            if not path.is_file() or not (folder/item/method/"grade.json").is_file():
                continue
            records=lines(path)
            if not records or any(x["instructions_sha256"]!=expected or
                    x["input"]["authorized_task"]!=case["instruction"] for x in records):
                raise ValueError("Mismatched native system or task")
            first=records[0]
            inputs=dict(first["input"])
            inputs.pop("execution_clock",None)
            inputs["view_history"]=[{k:v for k,v in meta.items() if k!="capture_ros"}
                                    for meta in inputs["view_history"]]
            controls[method]=(inputs,first["image_sha256"],len(records))
        if len(controls)!=2:
            report[item]={"paired":False,"count":len(controls)}
            continue
        left,right=controls["original"],controls["flexed"]
        if left[:2]!=right[:2]:
            raise ValueError("Different first input beyond measured clocks")
        report[item]=dict(paired=True,system_equal=True,source_equal=True,
            same_initial_input_excluding_clocks=True,requests={k:v[2] for k,v in controls.items()})
    return report


def extract(root):
    reg=read(root/"registration.json")
    cfg=reg["config"]
    summary=read(root/"summary.json")
    evidence={}
    results=[]
    missing=[]
    model_spec=Counter()
    calls=0
    reference=[]
    for case_id,m in reg["arm_order"]:
        folder=root/case_id/m
        if not (folder/"grade.json").exists():
            missing.append(dict(id=case_id,method=m,started=(folder/"start.json").exists(),
                         reason="insufficient prior reservations" if summary["used"]+cfg["per_arm"]>cfg["max_sends"]
                         else "no completed grade"))
            continue
        case=next(c for c in cfg["cases"] if c["id"]==case_id)
        old=read(folder/"grade.json")
        current=score(folder,case,cfg)
        if current!=old or old not in summary["rows"]:
            raise ValueError("Sealed grade cannot be reproduced: "+str(folder))
        robot=folder/"private/robot"
        ledger=lines(robot/"sends.jsonl")
        requests=lines(robot/"model_calls.jsonl")
        for j in ledger:
            model_spec[j["model"]+"/"+j["reasoning_effort"]]+=1
        if len(requests)!=len(ledger):
            raise ValueError("Dispatch, receipt mismatch")
        evidence[case_id+"/"+m]={str(f.relative_to(folder)):digest(f) for f in sorted(folder.rglob("*"))
            if f.is_file() and f.suffix in (".json",".jsonl",".jpg",".png") and
            not f.relative_to(folder).parts[0]=="simulation"}
        calls+=len(requests)
        timeline=lines(robot/"flex.jsonl")
        active=[e for e in timeline if e["event"]=="decision"]
        main=[e for e in timeline if e["event"]=="summary"]
        if main:
            reference+=main[0].get("local_decision_ms",[])
        results.append({**{k:old[k] for k in ("id","method","strict","errors",*COLS)},
           "decisions":[e["selected"] for e in active],
           "committed":[e["event"] for e in timeline if e["event"] in
                        ("defer-unsent","held-source-used","during-service","activate-released-work")],
           "source_delivered":len(old["early_delivered"]),
           "reply_characters":sum(len(json.dumps(j["output"],ensure_ascii=False,separators=(",",":")))
                                  for j in requests if "output" in j),
           "time_to_first_motion_s":old["first_action_s"],
           "refinements":sum(r["event"]=="hierarchical-reflection" for r in lines(robot/"baseline.jsonl"))})
    if calls!=summary["used"] or calls>cfg["max_sends"] or (calls and set(model_spec)!={"gpt-6.1-terra/medium"}):
        raise ValueError("Unexpected model or budget")
    groups={c["id"] for c in cfg["cases"]}
    complete={g for g in groups if set(r["method"] for r in results if r["id"]==g)==set(METHODS)}
    shown=[m for m in METHODS if any(r["method"]==m for r in results)]
    all_methods={m:aggregate([r for r in results if r["method"]==m]) for m in shown}
    matched={m:aggregate([r for r in results if r["method"]==m and r["id"] in complete])
             for m in METHODS} if complete else {}
    contrasts={}
    for m in shown:
        if m=="flexed" or "flexed" not in shown:
            continue
        good={r["id"] for r in results if r["method"]==m} & {r["id"] for r in results if r["method"]=="flexed"}
        if not good:
            continue
        lhs={r["id"]:r for r in results if r["method"]==m and r["id"] in good}
        rhs={r["id"]:r for r in results if r["method"]=="flexed" and r["id"] in good}
        reduced={k:1-sum(rhs[g][k] for g in sorted(good))/sum(lhs[g][k] for g in sorted(good))
                 for k in ("elapsed_s","capped_s","wait_s","calls") if sum(lhs[g][k] for g in good)>0}
        contrasts[m]=dict(paired=len(good),groups=sorted(good),base_strict=sum(x["strict"] for x in lhs.values()),
                          flex_strict=sum(x["strict"] for x in rhs.values()),
                          discordant_wins=sum(rhs[g]["strict"] and not lhs[g]["strict"] for g in good),
                          discordant_losses=sum(lhs[g]["strict"] and not rhs[g]["strict"] for g in good),
                          both_passed=sum(rhs[g]["strict"] and lhs[g]["strict"] for g in good),
                          descriptive_reduction=reduced)
    extra={}
    if cfg.get("policy",{}).get("native_memory"):
        extra["plain_prompt_audit"]=native_identity(root,cfg["cases"])
    return dict(id=cfg["id"],role="development",dispatches=calls,model=dict(model_spec),**extra,
                planned=len(reg["arm_order"]),sealed=len(results),missing=missing,all_observed=all_methods,
                complete_blocks=matched,contrasts=contrasts,decisions_ms=stats(reference),rows=results),evidence


def run(roots,out):
    out.mkdir(parents=True,exist_ok=False)
    reports=[]
    evidence={}
    for root in roots:
        summary,raw=extract(root)
        reports.append(summary)
        evidence[root.name]=raw
        print(root.name,summary["dispatches"],summary["sealed"],summary["missing"])
        for m,vs in summary["contrasts"].items():
            print(m,vs["paired"],round(100*vs["descriptive_reduction"]["capped_s"],2))
        write(out/(root.name+"-attribution.json"),compare(root))
    write(out/"fingerprints.json",evidence)
    write(out/"aggregate.json",dict(scope="Different revisions and previously exposed tasks. Do not pool versions.",
          studies=reports,total_matched_development_sends=sum(r["dispatches"] for r in reports)))
    print("Audit complete")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roots",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    run(args.roots,args.out)
