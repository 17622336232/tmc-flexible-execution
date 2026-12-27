"""Run changed initial contracts under an additional, conservative risk scenario."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from scripts import flexed_v8_supported_cost as updated
from scripts import flexed_v8_prefix_lab as trial
from scripts.flexed_v8_prefix_lab import lab
from scripts.flexed_v8_prefix_evidence import FULL
from scripts.flexed_v8_context_measure import save

TERMS=Path("docs/FLEXED_V8_PREFIX_REVIEW.md")
HASH="968166882a91143d6385150eb436b4b19a6e5c3fd11c8a6068597ea868cb5d53"


def cell(position):
    p,job=position
    prices=[]
    def policy(*args,**kw):
        plan,frame,schema,costs,opt,scope=args
        q=updated.decide(*args,**kw,cuts=trial.certified())
        t=updated.pt
        role=t.group_kind(plan,schema)
        origin=job[0] if p=="old" else lab.other.field.SOURCES[lab.other.field.GROUPS.index(job[0])]
        if p=="fresh":
            origin=lab.refs.new.ASSIGN[job[0]]
        data=t.comparison_series(plan,costs.prior)
        # Diagnostic only. The action was already chosen. This measurement
        # takes place outside the controller and must not change the decision.
        prices.append((origin,role,data,q))
        return q
    with patch.object(lab.paired,"decide",policy):
        row=trial.original_run((p,job,"empirical"))
    if len(prices)>1 or row["actual_requests"] or lab.identity(row)!=job:
        raise ValueError("Unexpected controller comparison")
    if not prices:
        return dict(row,review={"decision":"no-contract"})
    origin,field,raw,q=prices[0]
    remaining=[r for r in raw if FULL[int(r["block"].split("-")[-1])]!=origin]
    support=[]
    for src in (raw,remaining):
        _,count=updated.pt.historical_pairs(src,field,4,uniform=True)
        support.append(count["blocks"])
    return dict(row,review=dict(opening=origin,before=support[0],without_own=support[1],
                decision=q["why"],advance=q.get("changed",False),risk=q.get("receipt_risk",{}),
                decision_ms=q.get("compute_s",0.)*1000))


def agenda(history):
    subset=[]
    seen=set()
    for p,j in history:
        # Full retest for the two affected openings. On other tasks probe
        # an ordinary-clock prefix only, never use them for speed results.
        if j[0]==82:
            subset.append((p,j))
        elif j[-2]=="ordinary" and (p,j[0]) not in seen:
            subset.append((p,j))
            seen.add((p,j[0]))
    if len(subset)!=174 or len(set(subset))!=174:
        raise ValueError("Wrong diagnostic coverage")
    return subset


def signature(stamp,exact):
    if lab.digest(TERMS)!=HASH:
        raise ValueError("Protocol changed")
    own=lab.digest(Path(__file__))+lab.digest(Path(updated.__file__))
    return sha256((HASH+own+trial.version("empirical",stamp,exact)).encode()).hexdigest()


def run(path):
    start=perf_counter()
    trial.certified()
    history,stamp,exact=lab.references()
    tag=signature(stamp,exact)
    with path.open("x") as out:
        for pos in agenda(history):
            print(json.dumps(dict(cell(pos),lab_build=tag),allow_nan=False),file=out,flush=True)
    lab.checked_write(Path(str(path)+".times"),dict(hash=lab.digest(path),duration=perf_counter()-start,
                                                  version=tag,real_requests=0))


def report(path,dest):
    history,stamp,exact=lab.references()
    tag=signature(stamp,exact)
    jobs=agenda(history)
    allrows=lab.lines(path)
    meta,=lab.lines(Path(str(path)+".times"))
    lab.validate(allrows,jobs,tag)
    if meta["hash"]!=lab.digest(path) or meta["version"]!=tag or len(allrows)!=len(jobs):
        raise ValueError("Changed grid")
    detail=Counter()
    table=[]
    for r in allrows:
        q=r["review"]
        risk=q.get("risk",{})
        detail[(r["period"],q.get("opening"),r["task"],q.get("before"),q.get("without_own"),
                q["decision"],r.get("width"),risk.get("unidentified"),risk.get("opposite_tail"),
                r["complete"])]+=1
    for p in ("other","old"):
        rows=[r for r in allrows if r["task"]==82 and r["period"]==p]
        peers=[v for r in rows for v in history[p,lab.identity(r)]]
        tasks=[j for period,j in jobs if j[0]==82 and period==p]
        if len(rows)!=80 or any(x["without_overrun"]>1 for x in lab.controls(rows,schedule=lambda:tasks)):
            raise ValueError("Pre-observation variation")
        for s in lab.compare(rows+peers,modes=lab.ARMS,reverse=()):
            if s["task"]==82 and s["weight"]=="design":
                table.append(dict(s,period=p))
                if s["clock"]=="all":
                    print(p,s["arm"],s["total_s"],s["delivered"],s["clipped"])
    fields=("period","opening","task","full_support","excluding_own","decision","width",
            "unidentified","trigger_mismatch","accepted")
    save(dest,"LIMITS",[dict(zip(fields,k),cases=v) for k,v in detail.items()])
    save(dest,"COMPARISON",table)
    print(meta)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("journal",type=Path)
    parser.add_argument("--report",type=Path)
    opt=parser.parse_args()
    if opt.report:
        report(opt.journal,opt.report)
    else:
        run(opt.journal)
