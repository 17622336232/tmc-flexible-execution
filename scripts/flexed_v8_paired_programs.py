"""Time and verify the same two V8 program comparisons on the identical support."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from scripts import flexed_v8_matched_programs as unified
from scripts import flexed_v8_reference_programs as v1
from scripts.flexed_v8_mission_transfer import identity,digest,HOME,lines
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_integrated_report import compare,controls

PROTOCOL=Path("docs/FLEXED_V8_PAIRED_PROGRAMS.md")
LOCK="9b346efb5d2da3ed6f0d583518390fd9383e6c0cdf5f0602fdbc3f57b391eec7"
FIRST="2d343102d9e9f813c2ce9d498cc7f3970ba299ca7ff84f3cece664aed42ad069"
VIEWS=("empirical","independent")


def plan():
    old=HOME/"program01.jsonl"
    if digest(PROTOCOL)!=LOCK or digest(old)!=FIRST:
        raise ValueError("Changed comparison")
    packs,bases,k=v1.inputs()
    first=lines(old)
    if any(v["build"]!=k for v in first):
        raise ValueError("Changed older programs")
    stamped=sha256("".join((LOCK,k,FIRST,digest(Path(unified.__file__)),digest(Path(__file__)))).encode()).hexdigest()
    order=[(p,key) for p in v1.SECTIONS for key in packs[p]]
    if [(x["cohort"],identity(x)) for x in first]!=order:
        raise ValueError("Incomplete earlier comparison")
    # Eligibility is determined by the public pre-observation contract
    # of the deployment, never by later observations or clock conditions.
    contracts=defaultdict(set)
    for r in first:
        q=r["quote"]
        if q.get("alternative") in unified.ACTS:
            contracts[r["cohort"],r["task"]].add("compare")
        elif q.get("why")=="calculation-limit":
            continue
        else:
            contracts[r["cohort"],r["task"]].add("none")
    if any(len(v)!=1 for v in contracts.values()):
        raise ValueError("Varying admission of the same initial request")
    jobs=[(p,job,review) for p,job in order if contracts[p,job[0]]=={"compare"} for review in VIEWS]
    return packs,bases,first,stamped,jobs


def cell(item):
    p,job,check=item
    def rule(*args,**kw):
        return unified.decide(*args,**kw,strict=check=="independent")
    with patch.object(v1.pricing,"decide",rule):
        row=v1.cell((p,job))
    return dict(row,view=check)


def run(target):
    start=perf_counter()
    *_,tag,jobs=plan()
    with get_context("fork").Pool(2) as pool,target.open("x") as f:
        loaded=perf_counter()
        for key,r in zip(jobs,pool.imap(cell,jobs,chunksize=6)):
            if r["actual_requests"] or (r["cohort"],identity(r),r["view"])!=key:
                raise ValueError("Different comparison")
            print(json.dumps(dict(r,build=tag),allow_nan=False),file=f,flush=True)
    end=perf_counter()
    with Path(str(target)+".times").open("x") as f:
        print(json.dumps(dict(init=loaded-start,run_s=end-loaded,seconds=end-start,simulated=len(jobs),
                                   build=tag,digest=digest(target))),file=f)
    print(len(jobs),"completed",end-start)


def assess(target,prefix):
    packs,peers,first,tag,jobs=plan()
    times=lines(Path(str(target)+".times"))
    data=lines(target)
    if (times[0]["digest"]!=digest(target) or any(r["build"]!=tag for r in data)
            or [(r["cohort"],identity(r),r["view"]) for r in data]!=jobs):
        raise ValueError("Wrong material")
    print("failures",Counter(r.get("reason") for r in data if not r["complete"]))
    result=[]
    visibility=[]
    tags=Counter()
    for p in v1.SECTIONS:
        old=[dict(r,arm="deployed") for r in packs[p].values()]
        earlier=[dict(r,arm="first") for r in first if r["cohort"]==p]
        for mode in VIEWS:
            changed={identity(r):r for r in data if r["cohort"]==p and r["view"]==mode}
            own=[changed.get(k,v) for k,v in packs[p].items()]
            expected=list(controls(own,schedule=lambda:tuple(packs[p])))
            print(p,mode,"visible differences",sum(r["without_overrun"]>1 for r in expected))
            for row in own:
                q=row.get("quote",{})
                c=q.get("common") or {}
                name=q.get("alternative") or "unchanged" if q else "reused"
                code=(p,mode,row["task"],name,q.get("why","preserved"),
                       packs[p][identity(row)]["width"],row.get("width"))
                tags[code]+=1
                if c:
                    risk=c.get("risk",{})
                    scores=q["scores"]
                    visibility.append(dict(period=p,mode=mode,task=row["task"],
                        paired=c.get("paired"),cross=c.get("broad"),scope=c.get("scenarios"),
                        deadlines=risk.get("timeout"),uncertain=risk.get("uncertain"),
                        risk_moving=(scores or {}).get("moving",{}).get("risk_delta"),
                        risk_joint=(scores or {}).get("together",{}).get("risk_delta"),
                        value_moving=(scores or {}).get("moving",{}).get("gain_s"),
                        value_joint=(scores or {}).get("together",{}).get("gain_s"),error=c.get("error")))
            rows=compare(own+old+earlier+peers[p],modes=("flexed","deployed","first")+v1.new.PAPERS,reverse=())
            for x in rows:
                if x["weight"]=="design" and (x["clock"]=="all" or not x["task"]) or (
                        x["weight"]=="uniform" and x["clock"]=="all" and not x["task"]):
                    result.append(dict(x,period=p,mode=mode))
                if x["weight"]=="design" and x["clock"]=="all" and not x["task"] and x["arm"]=="flexed":
                    print("summary",x["delivered"],round(x["total_s"],3),round(x["calls"],3),
                          x["sparse"],x["missing"],x["clipped"])
    grouped=Counter(tuple(v.items()) for v in visibility)
    save(prefix,"RISK",[dict(dict(x),rows=n) for x,n in grouped.items()])
    save(prefix,"STEPS",[dict(zip(("period","mode","task","choice","reason","prior","new"),k),rows=n)
                             for k,n in tags.items()])
    save(prefix,"TABLE",result)
    save(prefix,"TIME",times)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--read",type=Path)
    args=p.parse_args()
    if args.read:
        assess(args.target,args.read)
    else:
        run(args.target)
