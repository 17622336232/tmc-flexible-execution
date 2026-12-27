"""End-to-end, interleaved comparisons at changed capability decisions."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from pathlib import Path
from unittest.mock import patch
import json

from scripts.flexed_v8_branch_trials import programs,launch,positions,key,digest,lines
from scripts.flexed_v8_parallel_quotes import MODES,timing,LOCK,save,GROUPS


def before(plan,schema,scope,options):
    """Reproduce the former overlay, never grant the disabled action."""
    return bool(scope.parallel and plan.advance),False


def plan(menu,mode):
    src,stops,flags,others=menu
    return src,stops,dict(flags,**MODES[mode]),others


def difference(home):
    def table(label):
        with (home/(label+"01_QUOTES.csv")).open() as f:
            rows=list(DictReader(f))
        if [(int(r["task"]),r["option"]) for r in rows]!=[(n,m) for n in GROUPS for m in MODES]:
            raise ValueError("Incorrect treatment table")
        return {(int(r["task"]),r["option"]):r for r in rows}
    a,b=table("before"),table("after")
    if digest(Path("docs/FLEXED_V8_PARALLEL_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed protocol")
    changes={}
    for k,r in a.items():
        old,new=int(r["width"]),int(b[k]["width"])
        if k[1] in ("full","forward") and any(r[t]!=b[k][t]
                for t in ("why","width","estimated_gain","paired","checks","unverified")):
            raise ValueError("Changed the normal comparison")
        if k[1]=="stopped" and b[k]["estimated_gain"]!=b[k]["estimated_s"]:
            raise ValueError("Unavailable movement was credited")
        if old!=new:
            changes[k]={"before":old,"after":new}
    return changes


def schedule(menus,changed):
    for j,v in enumerate(positions(menus)):
        n=v[0]
        for mode in MODES:
            if (n,mode) in changed:
                for step in (("before","after") if j%2==0 else ("after","before")):
                    yield v+(mode,step)


def identity(v):
    return key(v)+(v["mode"],v["version"])


def execute(home,path,resume):
    menus,_,=programs()
    selected=difference(home)
    targets=list(schedule(menus,selected))
    done=lines(path) if resume else []
    if list(map(identity,done))!=targets[:len(done)]:
        raise ValueError("Changed or repeated assignment")
    print("changes",selected,"jobs",len(targets),flush=True)
    original=timing.first_resources
    if len(done)<len(targets):
        with path.open("a" if resume else "x") as out:
            for task in targets[len(done):]:
                k,mode,version=task[0],task[-2],task[-1]
                # The earlier change to estimating last receipts is off
                # on both sides. The capability toggles reach all dispatches.
                params=plan(menus[k]["off"],mode)
                params=params[:2]+(dict(params[2],all_backup_time=True),params[3])
                how=original if version=="after" else before
                with patch.object(timing,"first_resources",how):
                    record=launch(params,task[:-2]+(version,))
                record.update(mode=mode,version=version)
                print(json.dumps(record,allow_nan=False),file=out,flush=True)
    rows=lines(path)
    print(digest(path),Counter((v["task"],v["complete"]) for v in rows),
          "timeouts",sum(r.get("clipped",0) for r in rows))
    print("illegal",sum(bool(v.get("G") or v["mode"]=="stopped" and v.get("P")) for v in rows))
    print("wrong width",sum(v.get("width")!=selected[v["task"],v["mode"]][v["version"]] for v in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    opt=p.parse_args()
    execute(opt.path.parent,opt.path,opt.resume)
