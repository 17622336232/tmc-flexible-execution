"""Where did full mission time go on each preregistered development block?

Keep role partitioning distinct from response correctness. A later controller
turn can also read a picture, so this is an accounting identity, not savings.
"""
from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean
import json

from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_generalization import ARM,GROUPS,FOLLOW_UP,PAIRED,config,code_id
from scripts.flexed_v8_cohort_report import SNAPSHOT,FOLLOW_DIGEST,save_table
from scripts.flexed_v8_paired_report import SNAPSHOT as PAIRED_DIGEST
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data,overlap_at,check_csv,safe_table

REG=(("development-1",GROUPS,SNAPSHOT),("development-2",FOLLOW_UP,FOLLOW_DIGEST),
     ("development-3",PAIRED,PAIRED_DIGEST))
COSTS=("entry_s","reader_s","controller_s","flight_s","shutter_s","other_s")
PUBLIC=Path("docs/FLEXED_V8_EXECUTION_ROLES.csv")


def measure(n,m,label):
    cfg=config(n)
    f=BASE/cfg["id"]/m
    row=audit(f,cfg)
    calls=lines(f/"private/robot/model_calls.jsonl")
    jobs,body,_=clock_data(f)
    grade=read(f/"grade.json")
    served=Counter(int(v["call"]) for v in grade["evidence"].values())
    if not row["dispatched"]==len(jobs)==len(calls) or not calls:
        raise ValueError("Missing actual call receipts")
    actions=lines(f/"private/robot/baseline.jsonl")
    logs=Counter(e.get("event") for e in actions)
    sums=Counter()
    counts=Counter()
    stream=[]
    for i,(c,job) in enumerate(zip(calls,jobs),1):
        if c["model"]!=cfg["model"] or c["reasoning_effort"]!=cfg["effort"]:
            raise ValueError("Different service")
        role="entry" if i==1 else ("reader" if c["input"].get("question_photos") else "controller")
        stream.append(role[0].upper())
        blocked=job[1]-job[0]-overlap_at([job],body,m)
        if blocked<-.00001:
            raise ValueError("Concurrent work exceeds dispatch")
        counts[role]+=1
        sums[role]+=max(0.,blocked)
        if served[i]:
            counts[role+"_evidence"]+=1
        if c.get("error"):
            counts["errors"]+=1
    if abs(sum(sums.values())-row["wait_s"])>.0001:
        raise ValueError("Different wait clocks")
    t=cfg["transfer"]
    scope=("pair" if t.get("mode")=="paired" else t.get("scope","gated"))
    return dict(next(safe_table([row])),version=label,family=t["family"],scene=t["scene"],scope=scope,
                trees=logs["behavior-tree"],local_assessments=logs["assessment"],
                reflections=logs["hierarchical-reflection"],programs=logs["program"],replans=logs["replan"],
                streamed_commands=logs["stream-dispatch"],
                roles="".join(stream),entry_s=round(sums["entry"],6),reader_s=round(sums["reader"],6),
                controller_s=round(sums["controller"],6),readers=counts["reader"],controllers=counts["controller"],
                reader_adoptions=counts["reader_evidence"],controller_adoptions=counts["controller_evidence"],
                failed_calls=counts["errors"])


def rebuild(reg=REG):
    rows=[]
    for label,ids,signature in reg:
        manifests=[read(BASE/config(n)["id"]/"registration.json") for n in ids]
        if (code_id(manifests)!=signature or len({r["world"] for r in manifests})!=len(ids)
                or any(config(n)!=r["config"] for n,r in zip(ids,manifests))):
            raise ValueError("Registration mismatch")
        for n in ids:
            rows.extend(measure(n,m,label) for m in config(n)["order"])
    return rows


def public(table=PUBLIC):
    rows=check_csv(table)
    keys=[(label,config(n)["id"],m) for label,ids,_ in REG for n in ids for m in config(n)["order"]]
    if [(r["version"],r["group"],r["method"]) for r in rows]!=keys:
        raise ValueError("Not a complete matched comparison")
    for r in rows:
        c=config(int(r["group"][-2:]))
        t=c["transfer"]
        role=r["roles"]
        scope=("pair" if t.get("mode")=="paired" else t.get("scope","gated"))
        if (r["scope"]!=scope or r["family"]!=t["family"] or r["scene"]!=t["scene"]
                or not role.startswith("E") or set(role[1:])-set("RC") or len(role)!=int(r["dispatched"])
                or len(role)>c["per_arm"] or not 0<=int(r["failed_calls"])<=len(role)
                or any(int(r[k])<0 or (int(r[k]) and m!=r["method"]) for m,ks in (
                    ("srdrone",("trees","local_assessments","reflections")),
                    ("typefly",("programs","replans","streamed_commands"))) for k in ks)
                or any(role.count(k)!=int(r[m+"s"]) or not 0<=int(r[m+"_adoptions"])<=role.count(k)
                       for k,m in (("C","controller"),("R","reader")))
                or abs(sum(float(r[k]) for k in COSTS)-float(r["elapsed_s"]))>.0001
                or abs(sum(float(r[k]) for k in COSTS[:3])-float(r["wait_s"]))>.0001):
            raise ValueError("Inconsistent clock partition")
    return rows


def breakdown(rows):
    """All attempts plus each comparator's own paired-success population."""
    by={}
    for r in rows:
        group=by.setdefault(r["group"],{})
        if r["method"] in group:
            raise ValueError("Repeated method")
        group[r["method"]]=r
    if not by or any(set(g)!=set(ARM) for g in by.values()):
        raise ValueError("Incomplete block")
    wins={}
    for m in ARM:
        values=[g[m] for g in by.values()]
        wins[m]=dict(passed=sum(v["passed"]=="True" for v in values),attempts=len(values),
                     restricted_s=mean(float(v["restricted_s"]) for v in values),
                     later_turn_groups=sum(int(v["controllers"])>0 for v in values),
                     reader_only_after_entry=sum("R" in v["roles"] and "C" not in v["roles"] for v in values),
                     entry_only=sum(v["roles"]=="E" for v in values),
                     later_turns=sum(int(v["controllers"]) for v in values),
                     recorded_reflections=sum(int(v["reflections"]) for v in values),
                     plans_with_stream=sum(int(v["streamed_commands"])>0 for v in values),
                     control_with_evidence=sum(int(v["controller_adoptions"]) for v in values))
    effects={}
    for m in ARM:
        if m=="flexed":
            continue
        good={k:g for k,g in by.items() if g[m]["passed"]==g["flexed"]["passed"]=="True"}
        if not good:
            effects[m]=dict(groups=[])
            continue
        def avg(method,field):
            return mean(float(g[method][field]) for g in good.values())
        delta={k:avg("flexed",k)-avg(m,k) for k in (*COSTS,"elapsed_s","wait_s","dispatched","fixed_6s")}
        if abs(delta["elapsed_s"]-sum(delta[k] for k in COSTS))>.0001:
            raise ValueError("Unexplained difference")
        effects[m]=dict(groups=list(good),difference=delta,matched_effect=-delta["elapsed_s"]/avg(m,"elapsed_s"),
                        serial_reference_s=avg(m,"serial_same_trace_s"),
                        flexed_s=avg("flexed","elapsed_s"),reference_s=avg(m,"elapsed_s"))
    return dict(arms=wins,contrasts=effects)


def summary(rows):
    result={}
    for version,_,_ in REG:
        subset=[v for v in rows if v["version"]==version]
        if not subset:
            continue
        by_scope={}
        for kind in sorted({v["scope"] for v in subset}):
            by_scope[kind]=breakdown([v for v in subset if v["scope"]==kind])
        result[version]=dict(all=breakdown(subset),scope=by_scope)
    return result


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--audit",action="store_true")
    ap.add_argument("--table",type=Path,default=PUBLIC)
    options=ap.parse_args()
    if options.write:
        save_table(options.table,rebuild())
    rows=public(options.table)
    if options.audit and rows!=[{k:str(v) for k,v in r.items()} for r in rebuild()]:
        raise ValueError("Changed receipts")
    print(json.dumps(summary(rows),indent=2))
