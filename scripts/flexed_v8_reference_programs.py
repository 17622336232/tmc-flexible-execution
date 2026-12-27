"""Paired complete offline re-evaluation on every supported old and new opening."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import paired_choice
from scripts import flexed_v8_mission_price as pricing
from scripts import flexed_v8_mission_transfer as new
from scripts import flexed_v8_fast_missions as old
from scripts.flexed_v8_integrated_report import controls,compare
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_mission_protocol import OFFLINE

RULE="811ecca93001ed4bbe81c23b208849b26009af21e05c7e18c3910b41731d30fe"
TRANSFERS="29275e896014f00a221e01c6a28e451e5d54529bf84f6a6c113f6845620a24cd"
SECTIONS=("old","fresh")


def inputs():
    grid,transfer=[new.HOME/name for name in ("grid01.jsonl","schedules01.jsonl")]
    h=new.digest(Path("docs/FLEXED_V8_REFERENCE_PROGRAMS.md"))
    if h!=RULE or new.digest(grid)!=OFFLINE or new.digest(transfer)!=TRANSFERS:
        raise ValueError("Different first-decision comparison")
    a,b=old.shared()
    subset,blocked=new.supported()
    key=new.fingerprint(subset,blocked)
    rows=new.lines(transfer)
    if any(r["build"]!=key for r in rows):
        raise ValueError("Different first proposals")
    originals=new.lines(grid)
    list(controls(originals,schedule=lambda:tuple(a)))
    list(controls(rows,schedule=lambda:new.tasks(subset)))
    def index(raw):
        return {new.identity(r):r for r in raw if r["arm"]=="flexed"}
    base=dict(old=index(originals),fresh=index(rows))
    peers=dict(old=[r for r in b if r["arm"] in new.PAPERS],
               fresh=[r for r in rows if r["arm"] in new.PAPERS])
    build=sha256((new.digest(Path(__file__))+new.digest(Path(pricing.__file__))+key+RULE+
                  OFFLINE+TRANSFERS+old.cache_key()).encode()).hexdigest()
    return base,peers,build


def cell(job):
    period,condition=job
    quote=[]
    def schedule(*args,**kwargs):
        q=pricing.decide(*args,**kwargs)
        quote.append({k:q.get(k) for k in ("selected","preferred","why","alternative","scores","common",
                         "versus","old_scores","set_deferred","return_order","compute_s")})
        return q
    # No live transport. Keep the old and new event models' respective
    # first offers, camera permissions, receipts and first clocks.
    with patch.object(paired_choice,"first_batch",schedule):
        answer=(old if period=="old" else new).cell(condition)
    if len(quote)>1 or answer["actual_requests"]:
        raise ValueError("Multiple price decisions or online request")
    return dict(answer,cohort=period,quote=quote[0] if quote else {})


def run(path):
    start=perf_counter()
    base,_,build=inputs()
    work=[(s,k) for s in SECTIONS for k in base[s]]
    with get_context("fork").Pool(2) as pool,path.open("x") as f:
        stamp=perf_counter()
        for request,row in zip(work,pool.imap(cell,work,chunksize=5)):
            if request!=(row["cohort"],new.identity(row)):
                raise ValueError("Different case")
            print(json.dumps(dict(row,build=build),allow_nan=False),file=f,flush=True)
    end=perf_counter()
    with Path(str(path)+".times").open("x") as stream:
        print(json.dumps(dict(build=build,rows=len(work),sha=new.digest(path),init_s=stamp-start,
                              grid_s=end-stamp,wall_s=end-start)),file=stream)
    print("sealed",len(work),end-start,new.digest(path))


def read(path,prefix):
    base,peers,build=inputs()
    rows=new.lines(path)
    timing=new.lines(Path(str(path)+".times"))
    if len(timing)!=1 or timing[0]["sha"]!=new.digest(path) or any(v["build"]!=build for v in rows):
        raise ValueError("Changed comparison")
    save(prefix,"TIMING",timing)
    tables=[]
    changes=[]
    for p in SECTIONS:
        group=[r for r in rows if r["cohort"]==p]
        audit=list(controls(group,schedule=lambda:tuple(base[p])))
        print(p,"early sensitivity",sum(x["without_overrun"]>1 for x in audit),
              "failed",Counter(x.get("reason","") for x in group if not x["complete"]))
        prior=[dict(r,arm="deployed") for r in base[p].values()]
        measures=compare(group+prior+peers[p],modes=("flexed","deployed")+new.PAPERS,reverse=())
        for v in measures:
            if v["clock"]=="all" or v["weight"]=="design" and v["task"]==0:
                tables.append(dict(v,period=p))
            if v["weight"]=="design" and v["clock"]=="all" and v["task"]==0:
                print(v["arm"],v["delivered"],round(v["total_s"],3),v["clipped"],v["sparse"],v["missing"])
        counts=Counter()
        for r in group:
            ref=base[p][new.identity(r)]
            q=r["quote"]
            action=(r.get("action"),r.get("observed"),r.get("legs"))
            was=(ref["action"],ref["observed"],ref["legs"])
            sig=(p,r["task"],q.get("alternative") or "unchanged-screen",
                 ref["width"],r.get("width",0),q.get("why","none"),action!=was)
            counts[sig]+=1
        for k,count in counts.items():
            changes.append(dict(zip(("period","task","choice","old","new","reason","changed"),k),count=count))
    save(prefix,"DATA",tables)
    save(prefix,"CHANGES",changes)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--read",type=Path)
    a=p.parse_args()
    if a.read:
        read(a.target,a.read)
    else:
        run(a.target)
