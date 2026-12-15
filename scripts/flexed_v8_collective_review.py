"""Does a recorded all-row conditional need a second read of identical frames?

Execute the pinned interpreter until its first real secondary request.
The test deletes one identical *statement* offline, never from the original
program or service ledger. No missing image, answer or terminal score is
supplied. A zero-duration sensitivity is not another successful flight.
"""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import sys

from research.flexed_v8.reference import MiniSpec,statements
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.mobile_baselines import requested_views
from research.flexed_v8.referee import read,lines
from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_material_protocol import (BASE,ALL_GROUPS,RELEASE_GROUPS,trial,controls)
from scripts.flexed_v8_mobile_analysis import clock_data
from scripts.flexed_v8_same_material import verified_run,seconds
from scripts.flexed_v8_cohort_report import save_table
from scripts.flexed_v8_diagnostics import write


def comparison(program,sites):
    """Only two adjacent identical, bare all-row probe calls. No assignment,
    no retry or branching body and no different snapshot or field.
    """
    commands=statements(program,True)
    edits=[]
    for i,s in enumerate(commands[:-1]):
        if s==commands[i+1] and s.startswith("p('") and s.endswith("');"):
            if set(requested_views(s[3:-3]))==set(sites):
                edits.append(i+1)
    if len(edits)!=1:
        return commands,None
    j=edits[0]
    return commands,commands[:j]+commands[j+1:]


def authorized(root,call,sites,schema):
    ask=call["input"]["question_photos"]
    if ({r["view"] for r in ask}!=set(sites) or len(ask)!=len(sites)
            or [q["image_id"] for q in ask]!=shown_ids(call["input"])
            or any(q["field"]!=schema.first for q in ask) or call.get("error")):
        raise ValueError("Different survey or missing job")
    frames={}
    for q,h in zip(ask,call["image_sha256"]):
        key=q["image_id"]
        meta=read(root/(key+".json"))
        if (meta["key"]!=q["view"] or meta["sha256"]!=h or
                sha256((root/(key+".jpg")).read_bytes()).hexdigest()!=h
                or meta["received"]>call["dispatched_monotonic_seconds"]):
            raise ValueError("Incompatible exposure")
        frames[key]=meta
    return frames


def reach(commands,sites,schema,calls,photos):
    python=os.environ.get("FLEXED_PYTHON310") or (sys.executable if sys.version_info>=(3,10)
        else str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"))
    epoch=next(iter(photos[0].values()))["epoch"]
    book=Ledger(sites,epoch,schema=schema)
    visited=[]
    queries=[]
    target=[]
    def step(op,args):
        key=args[0] if len(args)==1 else None
        if op=="v" and key in sites and key not in visited:
            visited.append(key)
            return True,False
        if op=="p" and set(visited)==set(sites) and len(queries)<len(calls):
            views=requested_views(key)
            idx=len(queries)
            sample=calls[idx]
            if views!=[q["view"] for q in sample["input"]["question_photos"]]:
                raise ValueError("Different order of images")
            got=book.accept(sample["output"],photos[idx],sample["return_monotonic_seconds"])
            if set(got)!=set(sites) or book.conflict or book.violations:
                raise ValueError("Incomplete support")
            queries.append(dict(book.facts))
            return book.facts[views[0]],False
        if op=="iv" and key in book.facts:
            return book.facts[key],False
        if op=="i" and key not in sites and key!="H" and book.permits(key):
            target.append(key)
            # No reply exists for the changed context. Stop at this boundary.
            return False,True
        raise ValueError("Outside measured comparison")
    parser=MiniSpec(step,python)
    try:
        parser.execute("")
        for command in commands:
            output=parser.execute(command)
            if target:
                break
            if output.get("replan"):
                raise ValueError("Different interpreter branch")
    finally:
        parser.close()
    if not target or not queries or any(q!=queries[0] for q in queries):
        raise ValueError("No common visible continuation")
    return len(queries),target[0],{v.name for v in book.outstanding}


def audit(n):
    cfg=trial(n)
    schema=controls(cfg)["inspection"]
    if not schema.collective:
        raise ValueError("Only an all-row gate")
    sites=tuple("S%d"%i for i in range(1,cfg["count"]+1))
    root,requests=verified_run(cfg,"typefly")
    original,one=comparison(requests[0]["output"].get("program",""),sites)
    base=root.parent.parent
    g=read(base/"grade.json")
    row=dict(group=n,passed=g["strict"],requests=len(requests),raw_s=round(g["elapsed_s"],6),
             repeated=one is not None,identical_images=False,same_facts=False,additional_context=False,
             locked_entry=False,all_owed="",repeat_s="",zero_service_s="")
    if one is None:
        return row
    first,second=requests[1:3]
    if (first["instructions_sha256"]!=second["instructions_sha256"] or
            first["image_sha256"]!=second["image_sha256"] or
            first["input"]["question_photos"]!=second["input"]["question_photos"]):
        raise ValueError("First pair is not comparable")
    calls=first,second
    pictures=[authorized(root,call,sites,schema) for call in calls]
    a,b=[reach(cmds,sites,schema,calls,pictures) for cmds in (original,one)]
    observed={e["call"]:e for e in lines(root/"scheduler.jsonl") if e["event"]=="receipt"}
    due=set(observed[2]["remaining"])
    if (a[0]!=2 or b[0]!=1 or a[1:]!=b[1:] or a[2]!=due or set(observed[3]["remaining"])!=due
            or not second["input"]["records"] or not due or not a[1] in due):
        raise ValueError("Missing measured proof")
    jobs,body,_=clock_data(base)
    start,end,_,_=jobs[2]
    if any(max(t,start)<min(u,end) for t,u,*_ in body) or abs(seconds(second)-(end-start))>1.e-5:
        raise ValueError("A serial clock is required")
    return dict(row,identical_images=True,same_facts=True,additional_context=True,
                locked_entry=True,all_owed=len(due),repeat_s=round(end-start,6),
                zero_service_s=round(g["elapsed_s"]-(end-start),6))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--table",type=Path)
    args=p.parse_args()
    rows=[audit(n) for n in ALL_GROUPS if n<=max(RELEASE_GROUPS)
          and (BASE/trial(n)["id"]/"typefly/digests.json").exists()
          and controls(trial(n))["inspection"].collective]
    write(args.file,rows)
    if args.table:
        save_table(args.table,rows)
    for r in rows:
        print(*r.values())
