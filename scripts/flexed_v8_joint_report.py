"""Full-attempt audit of preregistered four-way development runs.

Attribution checks condition on real completion and remain descriptive.
Unsuccessful attempts never leave the primary denominator. The optional
fixed-service clocks preserve the realised trace and are not fresh runs.
"""
from argparse import ArgumentParser
from collections import Counter
from statistics import mean,median
from pathlib import Path
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_joint_protocol import GROUPS,ARM,BASE,study
from scripts.flexed_v8_joint_control import NAMES
from scripts.flexed_v8_stage_bank import input_scope
from scripts.flexed_v8_material_report import verify_protocol,record,public

PROTOCOL="9488683bcb1bf9be78cb9cce6d1bd57f6c054ea61f9a543aa6cbeed750820e98"
METRICS=Path("docs/FLEXED_V8_JOINT_METRICS.csv")
VARIANT="joint-01"
FIXED=("fixed_3_5s","fixed_6s","fixed_9s")


def group_audit(cfg,folder,base):
    from scripts.flexed_v8_receipt_chain import admitted
    accepted,checks=admitted(folder,cfg)
    robot=folder/"private/robot"
    events=lines(robot/"scheduler.jsonl")
    jobs=lines(robot/"model_calls.jsonl")
    if cfg.get("receipt_guard"):
        from scripts.flexed_v8_confirm_audit import context
        jobs,additional=context(cfg,robot,jobs,events)
        checks.update(additional)
    receipts={r["call"]:r for r in events if r.get("event")=="receipt"}
    grade=read(folder/"grade.json")
    e=grade["evidence"]
    envelopes=Counter()
    for i,job in enumerate(jobs,1):
        packet=job["input"]
        probes=packet.get("question_photos") or []
        if not probes:
            continue
        ids=shown_ids(packet)
        if (input_scope(packet)!="instrument" or packet["authorized_task"]!=cfg["instruction"]
                or ids!=[q["image_id"] for q in probes] or len(ids)!=len(set(ids))
                or len(job["image_sha256"])!=len(ids)):
            raise ValueError("Dedicated sensor interface changed")
        fields=set(job.get("output") or {})
        answered=set(receipts.get(i,{}).get("accepted",()))
        asked={v["view"] for v in probes}
        if len(asked)!=len(probes):
            raise ValueError("Duplicate photo role")
        envelopes["observations"]+=1
        envelopes["extra_fields"]+=int(bool(fields-{"records"}))
        envelopes["incomplete_reads"]+=int(not asked<=answered)
        envelopes["incomplete_with_extra"]+=int(bool(fields-{"records"}) and not asked<=answered)
        if len(probes)<=1:
            continue
        envelopes["combined_jobs"]+=1
        envelopes["combined_fields"]+=len(asked)
        envelopes["combined_rows_accepted"]+=len(asked&answered)
        for q in probes:
            site=q["view"]
            if (site in e and accepted.get(site)==i and e[site]["source"]==q["image_id"]
                    and site in answered):
                envelopes["combined_evidence"]+=1
    if envelopes["observations"]!=base["readers"]:
        raise ValueError("Missing dedicated calls")
    grouping=[v for v in events if v.get("stage")=="grouping"]
    if len(grouping)>1:
        raise ValueError("Repeated first panel selection")
    selection=grouping[0] if grouping else {}
    if selection.get("changed"):
        if (not selection["proof"]["ok"] or not selection["scores"][selection["selected"]]["accepted"]
                or selection["compute_s"]>cfg["policy"]["compute_ms"]*.001):
            raise ValueError("Unpriced intervention")
        if base["first_observed_width"]:
            if (selection["selected"]=="together")!=(base["first_observed_width"]>1):
                raise ValueError("Reading width differs from active plan")
    photos={v["exposure"]:v for v in events if v["event"]=="advance-photo"}
    submitted=0
    used_before=0
    for event in events:
        if event["event"]!="advance" or not event["selected"].startswith("P"):
            continue
        k=event["site"]
        t=jobs[event["step"]-1]["return_monotonic_seconds"]
        taken=[name for name,v in photos.items() if v["site"]==k and v["step"]==event["step"]]
        if len(taken)>1:
            raise ValueError("Reused a pending slot")
        if not taken:
            continue
        submitted+=1
        if (photos[taken[0]]["received"]<t and grade["strict"] and k in accepted
                and k in e and e[k]["exposure"]==taken[0]):
            used_before+=1
    # Count measured shutter events and linked final sources separately
    # from a movement which finished after the receipt.
    if used_before>base["local_adopted"] or submitted>base["local_legs"]:
        raise ValueError("Unverified use of material")
    return dict(**{key:envelopes[key] for key in ("extra_fields","incomplete_reads","incomplete_with_extra",
                "combined_jobs","combined_fields","combined_rows_accepted","combined_evidence")},
                local_shutters=submitted,strict_early_material=used_before,
                pricing=selection.get("estimator",""),assigned_cases=selection.get("blocks",0),**checks)


def audit(groups):
    if tuple(groups)!=GROUPS[:len(groups)] or not groups:
        raise ValueError("Use a complete chronological prefix")
    verify_protocol(groups,PROTOCOL)
    output=[]
    for n in groups:
        cfg=study(n)
        for m in cfg["order"]:
            base=record(n,m,VARIANT)
            extra=group_audit(cfg,BASE/cfg["id"]/m,base)
            output.append(dict(base,task=NAMES[n],**extra))
    return output


def verify(path,groups,variant=VARIANT,names=NAMES):
    rows=public(path,groups,variant)
    for r in rows:
        num=lambda k:int(r[k])
        if (r["task"]!=names[int(r["group"][-2:])]
                or num("combined_jobs")!=sum(int(w)>1 for w in r["question_widths"].split())
                or not 0<=num("combined_rows_accepted")<=num("combined_fields")
                or not 0<=num("combined_evidence")<=num("combined_fields")
                or num("combined_evidence")>num("combined_rows_accepted")
                or not 0<=num("rebound_readings")<=num("shots")
                or r["receipt_chain"] not in ("True","False")
                or r["receipt_chain"]=="True" and (num("unmatched_reports") or num("activation_errors"))
                or not 0<=num("strict_early_material")<=num("local_shutters")<=num("local_legs")
                or num("strict_early_material") and r["passed"]!="True"
                or not 0<=num("incomplete_with_extra")<=num("incomplete_reads")<=num("readers")
                or not 0<=num("release_swaps")<=num("release_reviews")
                or r["width_changed"]=="True" and (r["method"]!="flexed" or r["delegated"]!="True")
                or r["passed"]!="True" and any(float(r[k])!=float(r["cap_s"]) for k in FIXED)):
            raise ValueError("Inconsistent attribution")
    return rows


def summary(rows):
    groups={}
    for r in rows:
        g=groups.setdefault(r["group"],{})
        if r["method"] in g:
            raise ValueError("Duplicate arm")
        g[r["method"]]=r
    if not groups or any(set(g)!=set(ARM) for g in groups.values()):
        raise ValueError("Incomplete group")
    ok=lambda r:str(r["passed"])=="True"
    common=[g for g in groups.values() if all(map(ok,g.values()))]
    def avg(rs,k):
        return round(mean(float(v[k]) for v in rs),6) if rs else ""
    for m in ARM:
        a=[g[m] for g in groups.values()]
        b=[g["flexed"] for g in groups.values()]
        paired=[(x,y) for x,y in zip(a,b) if ok(x) and ok(y)]
        dif=[float(x["restricted_s"])-float(y["restricted_s"]) for x,y in zip(a,b)]
        def saving(key):
            return round(100*(1-avg(b,key)/avg(a,key)),5)
        yield dict(method=m,positions=len(a),strict=sum(map(ok,a)),
                  delivered=sum(str(r["complete_except_transport"])=="True" for r in a),
                  **{k:avg(a,k) for k in ("restricted_s","wait_s","service_s","dispatched",
                                         "flight_s","shutter_s","overlap_s","decision_ms",*FIXED)},
                  all_four=len(common),all_four_mean_s=avg([g[m] for g in common],"elapsed_s"),
                  shared=len(paired),paired_mean_s=avg([x for x,y in paired],"elapsed_s"),
                  paired_flexed_s=avg([y for x,y in paired],"elapsed_s"),
                  flexed_faster=sum(v>1.e-5 for v in dif),flexed_slower=sum(v< -1.e-5 for v in dif),
                  median_gain_s=round(median(dif),6),flexed_pct=saving("restricted_s"),
                  fixed6_pct=saving("fixed_6s"),errors=sum(int(v["failed_calls"]) for v in a),
                  extra=sum(int(v["incomplete_with_extra"]) for v in a))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--end",type=int,choices=GROUPS,default=GROUPS[-1])
    parser.add_argument("--from-logs",action="store_true")
    parser.add_argument("--table",type=Path)
    parser.add_argument("--summary",type=Path)
    parser.add_argument("--verify",action="store_true")
    opt=parser.parse_args()
    groups=GROUPS[:GROUPS.index(opt.end)+1]
    if opt.from_logs:
        raw=audit(groups)
        if opt.table:
            save_table(opt.table,raw)
        if opt.verify:
            actual=verify(opt.table or METRICS,groups)
            if actual!=[{k:str(v) for k,v in row.items()} for row in raw]:
                raise ValueError("Published results disagree with sealed receipts")
    else:
        raw=verify(opt.table or METRICS,groups)
    counts=list(summary(raw))
    for r in counts:
        print(*(r[k] for k in ("method","strict","positions","restricted_s","wait_s","dispatched","flexed_pct")))
    if opt.summary:
        save_table(opt.summary,counts)
