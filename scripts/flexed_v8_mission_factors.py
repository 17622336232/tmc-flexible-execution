"""Separate a committed question schedule from subsequent permission to move.

The choice injection below exists only inside the synthetic event simulator.
No mode chooses from the future mask, fixture, time profile or measured result.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from research.flexed_v8 import paired_choice
from scripts import flexed_v8_mission_transfer as source
from scripts.flexed_v8_integrated_report import controls,compare
from scripts.flexed_v8_context_measure import save

DOC="e0ce5e97bfadcf1fcde214e38f1a00094496be54467a8fa41bb7c1c6b5f714cf"
PARENT="29275e896014f00a221e01c6a28e451e5d54529bf84f6a6c113f6845620a24cd"
MODES=("each-moving","each-still","batch-moving","batch-still")
SWITCH={a:dict(keep=a.startswith("each"),move=a.endswith("moving")) for a in MODES}


def inputs():
    root=source.HOME/"schedules01.jsonl"
    doc=Path("docs/FLEXED_V8_MISSION_FACTORS.md")
    if source.digest(doc)!=DOC or source.digest(root)!=PARENT:
        raise ValueError("Wrong source grid")
    subset,blocked=source.supported()
    key=source.fingerprint(subset,blocked)
    rows=source.lines(root)
    list(controls(rows,schedule=lambda:source.tasks(subset)))
    if any(x["build"]!=key or not x["complete"] for x in rows):
        raise ValueError("Unmatched observations")
    return rows,sha256((key+PARENT+DOC+source.digest(Path(__file__))).encode()).hexdigest()


def assignment(rows):
    result={}
    for row in rows:
        if row["arm"] not in ("flexed","no-forward"):
            continue
        mode={1:"each",4:"batch"}[row["width"]]+("-moving" if row["arm"]=="flexed" else "-still")
        key=source.identity(row)[:-1]
        cell=result.setdefault(key,{})
        if mode in cell:
            raise ValueError("Duplicate cell")
        cell[mode]=dict(row,arm=mode,reference=row["arm"])
    return result


def assign(current,keep):
    """A control holds the GPT choice. The intervention must be a certified candidate."""
    def fixed(p,f,s,c,o,scope,*,delayed=False):
        if p.batch or delayed:
            raise ValueError("An explicit different incumbent")
        opts=o if keep else dict(o,disable_forward=True,required_transit=False)
        v=current(p,f,s,c,opts,scope,delayed=delayed)
        if keep:
            out=dict(v,selected="each",changed=False,why="hold-original")
            for k in ("return_order","set_deferred"):
                out.pop(k,None)
            return out
        if (not v["changed"] or v["selected"]!="together" or
                not v["proof"]["ok"] or not v["scores"]["together"]["accepted"]):
            raise ValueError("No admissible joint proposal")
        return v
    return fixed


def run_cell(job):
    name=job[-1]
    flags=SWITCH[name]
    m="flexed" if flags["move"] else "no-forward"
    with patch.object(paired_choice,"first_batch",assign(paired_choice.first_batch,flags["keep"])):
        r=source.cell(job[:-1]+(m,))
    return dict(r,arm=name,reference="")


def build(target):
    start=perf_counter()
    inputs_data,build_id=inputs()
    known=assignment(inputs_data)
    work=[cell+(m,) for cell,q in known.items() for m in MODES if m not in q]
    with get_context("fork").Pool(2) as pool, target.open("x") as stream:
        load=perf_counter()
        for job,row in zip(work,pool.imap(run_cell,work,chunksize=5)):
            if source.identity(row)!=job or row["actual_requests"]:
                raise RuntimeError("Misrouted intervention")
            print(json.dumps(dict(row,build=build_id),allow_nan=False),file=stream,flush=True)
    print(len(work),"elapsed",round(perf_counter()-start,3),"run",round(perf_counter()-load,3),
          "digest",source.digest(target))

def inspect(target,prefix):
    data,tag=inputs()
    cells=assignment(data)
    supplemental=source.lines(target)
    print("failures",Counter(r.get("reason") for r in supplemental if not r["complete"]))
    for r in supplemental:
        key=source.identity(r)[:-1]
        if (r["build"]!=tag or r["reference"] or r["arm"] in cells[key] or
                r["arm"] not in MODES):
            raise ValueError("Different or redundant intervention")
        cells[key][r["arm"]]=r
    raw=[q[m] for q in cells.values() for m in MODES]
    def schedule():
        return (k+(m,) for k in cells for m in MODES)
    observation=list(controls(raw,schedule=schedule,treatments=SWITCH))
    if any(x["without_overrun"]>1 for x in observation):
        raise ValueError("Future-dependent action")
    for v in raw:
        opts=SWITCH[v["arm"]]
        if v["complete"] and (v["width"]!=(1 if opts["keep"] else 4)
                             or v["G"] and not opts["move"]):
            raise ValueError("Unbound intervention")
    # Compare() uses the key 'flexed' as the named peer, not as an input.
    table=[dict(v,arm="flexed") if v["arm"]==MODES[0] else v for v in raw]
    results=list(compare(table,modes=("flexed",)+MODES[1:],reverse=()))
    for item in results:
        if item["arm"]=="flexed":
            item["arm"]=MODES[0]
        g=item["arm"]
        item["tail_calls"]=None if item["calls"] is None else item["calls"]-(
            5 if SWITCH[g]["keep"] else 2)
        item.pop("deferred")
    save(prefix,"CROSS",results)
    save(prefix,"SOURCE",[dict(arm=m,task=k,old=sum(bool(v["reference"]) for v in raw
             if v["task"]==k and v["arm"]==m),new=sum(not v["reference"] for v in raw
             if v["task"]==k and v["arm"]==m)) for k in sorted({x["task"] for x in raw}) for m in MODES])
    for v in results:
        if v["weight"]=="design" and v["clock"]=="all":
            print(v["task"],v["arm"],v["delivered"],v["clipped"],v["sparse"],v["missing"],
                  *[round(v[k],3) if v[k]!=None else None for k in ("total_s","calls","wait","travel","tail_calls")])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("target",type=Path)
    p.add_argument("--read",type=Path)
    args=p.parse_args()
    if args.read:
        inspect(args.target,args.read)
    else:
        build(args.target)
