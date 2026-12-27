"""Replay complete missions, sharing fixed paper runs but never live responses.

A Linux fork loads the archived history once. Workers receive only an event
camera, clock and the original offer. They cannot submit any GPT calls.
The single writer journals every completed result in schedule order.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import json
from scripts.flexed_v8_integrated_trials import trial,parameters,identity,lines,digest
from scripts.flexed_v8_integrated_report import controls,compare,REVERSE
from scripts.flexed_v8_factors import reference
from scripts.flexed_v8_context_measure import save

HOME=Path("outputs/flexed-v8/mission-03")
TERMS=Path("docs/FLEXED_V8_MISSION_PROTOCOL.md")
LOCK="a9cc1fb13c4bc5402dcab4f289608d5bd3046cbabfe90208434f46c01b0bfda1"
GRID=HOME.parent/"integrated-01/grid01.jsonl"
PAPERS=("srdrone","typefly")
METHODS=("flexed","past","unchanged",*PAPERS)
CUTOFF=87


@lru_cache(None)
def shared():
    if digest(TERMS)!=LOCK:
        raise ValueError("Not the registered experiment")
    rows=reference(GRID)
    names=set(METHODS+REVERSE)
    seeds={}
    carry=[]
    for v in rows:
        arm=v["arm"]
        if arm=="flexed":
            seeds[identity(v)]=v
            carry.append(dict(v,arm="past"))
        elif arm in names:
            carry.append(v)
    if len(seeds)!=490 or any(not v["complete"] or v["actual_requests"] for v in carry):
        raise ValueError("Incomplete fixed comparison")
    return seeds,carry


def cache_key():
    from hashlib import sha256
    core=sorted(Path("research/flexed_v8").glob("*.py"))
    support=[Path(__file__),TERMS,GRID]
    support.extend(Path("scripts/flexed_v8_"+s+".py") for s in
          ("integrated","integrated_trials","integrated_report","connected","live_slots",
           "mixed_compare","receipt_harness","bundle_control","stage_control","custody_prior"))
    return sha256("".join(map(digest,core+support)).encode()).hexdigest()


def cell(job):
    return trial(job,None,table=parameters(CUTOFF))


def run(path,workers,resume):
    if not 1<=workers<=6:
        raise ValueError("A bounded offline pool is required")
    start=perf_counter()
    plan=list(shared()[0])
    table=parameters(CUTOFF)
    if not all(tuple(plan[i][:-1])==identity(shared()[0][plan[i]])[:-1] for i in range(len(plan))):
        raise ValueError("Invalid position index")
    version=cache_key()
    path.parent.mkdir(exist_ok=True,parents=True)
    old=lines(path) if resume else []
    if ([identity(r) for r in old]!=plan[:len(old)] or
            any(r["build"]!=version or r["actual_requests"] for r in old)):
        raise ValueError("Changed controller or completion prefix")
    if len(old)==len(plan):
        return
    # No raw model, client, lock, log or simulator connection in these workers.
    with get_context("fork").Pool(workers) as agents:
        init=perf_counter()
        with path.open("a" if resume else "x") as writer:
            for i,v in enumerate(agents.imap(cell,plan[len(old):],chunksize=4),len(old)):
                if identity(v)!=plan[i] or v["actual_requests"]:
                    raise ValueError("Unexpected service or job")
                print(json.dumps(dict(v,build=version),allow_nan=False),file=writer,flush=True)
                if (i+1)%100==0:
                    print("closed",i+1,flush=True)
    end=perf_counter()
    record=dict(build=version,first=len(old),cells=len(plan)-len(old),workers=workers,
                setup_s=init-start,wall_s=end-start,grid_s=end-init,sha256=digest(path))
    with Path(str(path)+".times").open("a") as stream:
        print(json.dumps(record),file=stream)
    print(record,flush=True)


def report(path,prefix):
    archive=lines(Path(str(path)+".times"))
    rows=lines(path)
    if (not archive or archive[-1]["sha256"]!=digest(path) or len(rows)!=490
          or any(r["build"]!=archive[-1]["build"] for r in rows)):
        raise ValueError("Changed offline record")
    base,carry=shared()
    pre=list(controls(rows,schedule=lambda:tuple(base)))
    changed=[]
    for v in rows:
        original=base[identity(v)]
        if v.get("complete"):
            changed.append(dict(task=v["task"],clock=v["phase"],old=original["width"],
                width=v["width"],departure=v["action"]!=original["action"],
                n=v["calls"]-original["calls"],gain=original["elapsed"]-v["elapsed"],
                certificate=bool(v["measurement"].get("proof")),
                miss=v.get("missing"),thin=v.get("thin"),cpu=v["cpu_ms"]))
    counts=Counter((r["task"],r["old"],r["width"]) for r in changed)
    prices=list(compare(rows+carry,modes=METHODS))
    save(prefix,"TIMING",archive)
    save(prefix,"TABLE",[v for v in prices if v["weight"]=="design" and
                         (not v["task"] or v["clock"]=="all")])
    save(prefix,"CHANGES",[dict(task=k[0],old=k[1],new=k[2],count=v) for k,v in sorted(counts.items())])
    print("cell outcomes",Counter(x["complete"] for x in rows),counts,
          "observable variants",sum(v["without_overrun"]>1 for v in pre),
          "miss",sum(x["miss"] or x["thin"] for x in changed),
          "clipped",sum(x.get("clipped",0) for x in rows))
    for a in prices:
        if not a["task"] and a["clock"]=="all" and a["weight"]=="design":
            print(a["arm"],*[round(a[k],3) if a.get(k) is not None else None
                              for k in ("total_s","wait","calls","algorithm_ms")])
    return rows


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--read",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    if args.read:
        report(args.path,args.read)
    else:
        run(args.path,args.workers,args.resume)
