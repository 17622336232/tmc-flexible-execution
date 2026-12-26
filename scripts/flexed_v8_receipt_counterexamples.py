"""Negative controls on sealed real logs. No mutations outside private copies.

Only the post-run verifier is exercised. Arrival and image evidence are
unchanged. A withheld event must not support a report. Delaying receipt
past a disputed dispatch must invalidate that permission. A later true
reading cannot launder a contradiction in a prior raw reading.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8 import mobile_referee as judge
from research.flexed_v8.history import digest
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_field_protocol import study,BASE,ARM,GROUPS
from scripts.flexed_v8_cohort_report import save_table


def perturb(cfg,folder,request_id,site,mode,*,late=None):
    if not cfg.get("receipt_guard") or mode not in ("withhold","delayed","contradict"):
        raise ValueError("Expected the stronger receipt protocol")
    def altered(p):
        rows=lines(p)
        if mode=="contradict" and p.name=="model_calls.jsonl":
            job=rows[request_id-1]
            matches=[v for v in job["output"]["records"] if v["object_id"]==site]
            item,=matches
            negative=deepcopy(item)
            field,=negative["facts"]
            value=negative["facts"][field]
            if type(value) not in (bool,int):
                raise ValueError("Only scalar counterexamples")
            negative["facts"][field]=not value if type(value) is bool else value+1
            # The contradictory statement is added to the raw log. Never
            # add it to the admission event.
            job["output"]["records"].append(negative)
        if p.name=="scheduler.jsonl" and mode!="contradict":
            event,=[r for r in rows if r["event"]=="receipt" and r["call"]==request_id]
            if site not in event["accepted"]:
                raise ValueError("This receipt never authorized the field")
            if mode=="delayed":
                if not late or late<=event["t"]:
                    raise ValueError("No time reversal in control")
                event["t"]=late
            else:
                event["accepted"]=[k for k in event["accepted"] if k!=site]
        return rows
    with patch.object(judge,"lines",altered):
        return judge.score(folder,cfg)


def check(n,m):
    cfg=study(n)
    folder=BASE/cfg["id"]/m
    seals=read(folder/"digests.json")
    for key,val in seals.items():
        if digest(folder/key)!=val:
            raise ValueError("Changed seal")
    real=read(folder/"grade.json")
    if judge.score(folder,cfg)!=real:
        raise ValueError("Changed unmodified verdict")
    jobs=lines(folder/"private/robot/model_calls.jsonl")
    data=dict(group=n,method=m,original=real["strict"],withhold=0,contradict=0,delayed=0)
    if real["strict"] and cfg["transfer"].get("mode")!="paired":
        for site,proof in real["evidence"].items():
            row=jobs[proof["call"]-1]
            if not site.startswith("S") or not row["input"].get("question_photos"):
                continue
            # A later repeat of the same accepted field could legitimately
            # restore it; omit that single-entry intervention.
            if sum(site in item["accepted"] for item in lines(folder/"private/robot/scheduler.jsonl")
                   if item["event"]=="receipt")!=1:
                continue
            for mode,error in (("withhold","unsupported:"+site),("contradict","conflicting-judgments")):
                changed=perturb(cfg,folder,proof["call"],site,mode)
                if changed["strict"] or error not in changed["failures"]:
                    raise ValueError("Insufficient evidence was accepted")
                data[mode]+=1
            target="D"+site[1:]
            item=real["evidence"].get(target)
            if item and jobs[item["call"]-1]["input"].get("question_photos"):
                late=jobs[item["call"]-1]["dispatched_monotonic_seconds"]+.001
                changed=perturb(cfg,folder,proof["call"],site,"delayed",late=late)
                if changed["strict"] or "permission-send:"+target not in changed["failures"]:
                    raise ValueError("The raw but unactivated statement unlocked a read")
                data["delayed"]+=1
    if judge.score(folder,cfg)!=real or any(digest(folder/k)!=v for k,v in seals.items()):
        raise ValueError("Mutation escaped the isolated verifier")
    return data


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    p.add_argument("--table",type=Path)
    a=p.parse_args()
    rows=[check(n,m) for n in GROUPS if n<=a.end for m in ARM]
    if a.table:
        save_table(a.table,rows)
    print({k:sum(r[k] for r in rows) for k in ("original","withhold","contradict","delayed")})
