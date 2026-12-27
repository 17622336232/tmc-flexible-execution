"""Resume-safe offline workbench. No network transport, paid endpoint or live robot.

Use the exact first controller proposals and full actuator. A changed policy
may only write to a new, identified series. Reference results come from the
same sealed inputs. The screening prefix is balanced over service profiles.
"""
import argparse
import csv
import fcntl
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

from research.flexed_v8 import paired_choice
from scripts import flexed_v8_reference_programs as refs
from scripts import flexed_v8_matched_programs as paired
from scripts import flexed_v8_other_openings as other
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_mission_transfer import HOME,lines,digest,identity,controls,compare
from scripts.flexed_v8_mission_protocol import PACK_HASH

LAB=HOME/"iterations"
EARLY="94f17de530c0f2133d931a110af47276dc0da77675c17231bf5f3f63fd5c2932"
CANDIDATES=("empirical","independent")
COHORTS=("other","old","fresh")
ARMS=("flexed","deployed","srdrone","typefly")


def staging(cells):
    """Fix the screening set before running a policy or reading a score."""
    groups={}
    for period,job in cells:
        n,mask,fixture,phase,name=job
        if name!="flexed":
            raise ValueError("Only a new candidate is evaluated")
        groups.setdefault((period,n,phase),[]).append((period,job))
    prefix=[]
    for group,items in sorted(groups.items()):
        ordered=sorted(items,key=lambda x:x[1][1:3])
        prefix.append(ordered[0])
        if len(ordered)>1:
            prefix.append(ordered[-1])
    done=set(prefix)
    queue=prefix+[v for v in cells if v not in done]
    if len(set(queue))!=len(queue) or len(queue)!=len(cells):
        raise ValueError("Duplicate or omitted task")
    return queue,len(prefix)


def references():
    bases,peers,stamp=refs.inputs()
    root=HOME/"other01.jsonl"
    if digest(root)!=EARLY:
        raise ValueError("Modified earlier program")
    early=lines(root)
    exact=other.key()
    if any(r["build"]!=exact for r in early):
        raise ValueError("A reference input changed. Rebuild that suite first.")
    bases["other"]={identity(r)[:-1]+("flexed",):dict(r,arm="flexed")
                      for r in early if r["arm"]=="deployed"}
    peers["other"]=[r for r in early if r["arm"] in ARMS[2:]]
    history={}
    for name in COHORTS:
        sample={identity(v) for v in peers[name]}
        if len(sample)!=2*len(bases[name]) or len(peers[name])!=len(sample):
            raise ValueError("Inconsistent control positions")
        for job,record in bases[name].items():
            if record["actual_requests"] or not record.get("complete"):
                raise ValueError("Missing original comparison")
            history[name,job]=[dict(record,arm="deployed")]
        for r in peers[name]:
            if r["arm"] not in ARMS[2:] or r["actual_requests"]:
                raise ValueError("Not an offline control")
            history[name,identity(r)[:-1]+("flexed",)].append(r)
    if any({q["arm"] for q in lst}!=set(ARMS[1:]) for lst in history.values()):
        raise ValueError("Incomplete control set")
    return history,stamp,exact


def release(candidate,stamp,exact):
    if candidate not in CANDIDATES:
        raise ValueError("Unknown candidate")
    files=(Path(__file__),Path(paired.__file__),Path(other.__file__),Path(refs.pricing.__file__))
    key=[candidate,stamp,exact,PACK_HASH,refs.TRANSFERS,EARLY,*map(digest,files)]
    return sha256("|".join(key).encode()).hexdigest()


def evaluate(item):
    period,job,candidate=item
    def quote(*args,**kwargs):
        return paired.decide(*args,**kwargs,strict=candidate=="independent")
    if period=="other":
        # Only the chooser is changed. Keep the actual work proposal.
        name="independent" if candidate=="independent" else "flexed"
        r=other.cell(job[:-1]+(name,))
    elif period in ("fresh","old"):
        with patch.object(paired_choice,"first_batch",quote):
            r=(refs.new if period=="fresh" else refs.old).cell(job)
    else:
        raise ValueError("Different collection")
    if r["actual_requests"] or identity(r)[:-1]!=job[:-1]:
        raise ValueError("An external request or wrong task cannot enter this study")
    return dict(r,arm="flexed",period=period)


def validate(rows,agenda,build):
    if len(rows)>len(agenda):
        raise ValueError("Trailing record")
    for v,item in zip(rows,agenda):
        if (v.get("lab_build")!=build or (v.get("period"),identity(v))!=item or
                v["actual_requests"]!=0):
            raise ValueError("A different implementation or condition is already recorded")


def rollup(archive,prefix,rows,history,agenda):
    summaries=[]
    for name in COHORTS:
        targets=[r for r in rows if r["period"]==name]
        if not targets:
            continue
        expected=[k for s,k in agenda if s==name]
        checks=list(controls(targets,schedule=lambda:expected))
        changed=sum(1 for v in checks if v["without_overrun"]>1)
        cohort=list(targets)
        for x in targets:
            cohort.extend(history[name,identity(x)])
        for stat in compare(cohort,modes=ARMS,reverse=()):
            if stat["weight"]=="design" and stat["clock"]=="all":
                summaries.append(dict(stat,period=name,unexplained_first_moves=changed))
        view=[v for v in summaries if v["period"]==name and v["task"]==0]
        print(name,"positions",len(targets),"unexpected pre-observation variation",changed)
        for arm in view:
            print("  %-10s %4d done  %7.2fs   blocked %6s   calls %5s   clipped %d"%
                  (arm["arm"],arm["delivered"],arm["total_s"],
                   round(arm["wait"],2) if arm["wait"]!=None else "-",
                   round(arm["calls"],2) if arm["calls"]!=None else "-",arm["clipped"]))
    save(archive/prefix,"PAIR",summaries)


def manifest(name,signature,jobs,quick,workers):
    return dict(candidate=name,signature=signature,quick=quick,full=len(jobs),workers=workers,
         order=sha256(json.dumps(jobs,separators=(",",":")).encode()).hexdigest(),
         natural_online=False,new_requests=0)

def checked_write(path,data):
    payload=json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n"
    if path.exists():
        if path.read_text()!=payload:
            raise ValueError("Existing result has a different fingerprint")
        return
    # Under the series lock. A partial tmp file never becomes a result.
    import tempfile,os
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False,prefix=".preparing-") as f:
        f.write(payload)
    os.replace(f.name,path)


def append(archive,index,record,chain):
    payload=json.dumps(record,allow_nan=False,sort_keys=True,separators=(",",":"))
    tag=sha256((chain+payload).encode()).hexdigest()
    checked_write(archive/("%05d.json"%index),dict(data=record,chain=tag))
    return tag


def recovered(archive,agenda,build):
    result=[]
    chain=build
    for i,path in enumerate(sorted(archive.glob("[0-9]*.json"))):
        d=json.loads(path.read_text())
        if path.name!="%05d.json"%i:
            raise ValueError("Noncontiguous simulation journal")
        chain=append(archive,i,d["data"],chain)
        result.append(d["data"])
    validate(result,agenda,build)
    return result,chain


def run(label,candidate,workers,full=False,stop_after=None):
    start=perf_counter()
    if (not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}",label) or not 1<=workers<=4
            or stop_after!=None and stop_after<1):
        raise ValueError("Use a local series name, one to four workers and positive counts")
    archive=LAB/label
    if archive.is_symlink():
        raise ValueError("Refuse to write outside the offline series")
    archive.mkdir(parents=True,exist_ok=True)
    with (archive/"series.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        history,stamp,exact=references()
        agenda,quick=staging(list(history))
        tag=release(candidate,stamp,exact)
        checked_write(archive/"series.json",manifest(candidate,tag,agenda,quick,workers))
        results,chain=recovered(archive,agenda,tag)
        end=len(agenda) if full else quick
        previous=min(end,len(results))
        goal=min(end,previous+stop_after) if stop_after else end
        jobs=[(p,k,candidate) for p,k in agenda[previous:goal]]
        print("offline",candidate,label,"stored",previous,"new",len(jobs),
              "screen",quick,"full",len(agenda),flush=True)
        loaded=perf_counter()
        if jobs:
            with get_context("fork").Pool(workers) as pool:
                for i,answer in enumerate(pool.imap(evaluate,jobs,chunksize=3),previous):
                    v=dict(answer,lab_build=tag)
                    validate([v],[agenda[i]],tag)
                    chain=append(archive,i,v,chain)
                    results.append(v)
        completed=perf_counter()
        if len(results)>=end:
            # Fresh events contain Python tuples, recovered ones JSON
            # arrays. Always verify the actual persisted events, including
            # a completely new run, before comparing the observed groups.
            results,verified=recovered(archive,agenda,tag)
            if chain!=verified:
                raise ValueError("The new records are not the sealed prefix")
            rollup(archive,"FULL" if full else "SCREEN",results[:end],history,agenda[:end])
        end_time=perf_counter()
        stats=dict(label=label,level="full" if full else "screen",stored=previous,
             newly_simulated=len(jobs),covered=min(len(results),end),requested=end,
             reference_rows=3*end if len(results)>=end else 0,build=tag,
             new_model_requests=0,elapsed_s=end_time-start,setup_s=loaded-start,
             run_s=completed-loaded,verified_chain=chain)
        with (archive/"runs.jsonl").open("a") as log:
            print(json.dumps(stats,allow_nan=False),file=log)
        print("sealed %d/%d, %.2fs including %.2fs setup, no model requests"%
              (min(end,len(results)),end,stats["elapsed_s"],stats["setup_s"]))


def published():
    root=Path("docs")
    print("Published offline comparisons. No robot, model or simulator started.")
    for file,view in (("ORIGINS","other"),("PAIRED",None)):
        with (root/("FLEXED_V8_PROGRAM_"+file+".csv")).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (r["weight"]=="design" and r["task"]=="0" and r["clock"]=="all"
                     and r.get("coverage","all")=="all" and r.get("mode","empirical")=="empirical"
                     and r["arm"] in ARMS):
                    print("%-8s %-11s %3s conditions %7.2fs"%
                            (view or r["period"],r["arm"],r["rows"],float(r["total_s"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label",nargs="?")
    p.add_argument("--published",action="store_true",help="only inspect public tables")
    p.add_argument("--candidate",choices=CANDIDATES,default=CANDIDATES[0])
    p.add_argument("--full",action="store_true",help="extend the exact same screen to all positions")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--stop-after",type=int,help="safe checkpoint after this many new simulations")
    a=p.parse_args()
    if a.published:
        published()
    elif not a.label:
        p.error("Specify a new or existing offline label or use --published")
    else:
        run(a.label,a.candidate,a.workers,a.full,a.stop_after)
