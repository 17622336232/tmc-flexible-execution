"""Compare only changes in the held capability experiment. Keep adverse cells."""
from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path
from statistics import mean
from collections import Counter
import json
from scripts.flexed_v8_parallel_missions import (difference,schedule,programs,positions,
                          identity,plan,launch,key,digest,lines,save)
from scripts.flexed_v8_design_support import design
from scripts.flexed_v8_bundle_results import prefix_check

PRIOR="397ecc2cf704c0ea8dbc674ac785d6a7e5edf0ca530f90aef77f02a3c85ad50c"
INFO="89486e552c72727bf36331bda08ee3aceebcf10cb0f82f33341b35ad6b4eae6e"


def prices(home):
    tables={}
    for tag in ("before","after","bound"):
        with (home/(tag+"01_QUOTES.csv")).open() as f:
            tables[tag]={(int(q["task"]),q["option"]):q for q in DictReader(f)}
    if digest(Path("docs/FLEXED_V8_PHOTO_WINDOW_PROTOCOL.md"))!=INFO:
        raise ValueError("Changed photo ceiling")
    if len(set(tuple(v) for v in tables.values()))!=1:
        raise ValueError("Incomplete pricing")
    for k,r in tables["bound"].items():
        if k[1]!="local" and any(r[t]!=tables["after"][k][t] for t in
                              ("width","why","estimated_gain","paired","checks","unverified")):
            raise ValueError("Changed a different capability")
    return tables


def jobs(home):
    menus,_=programs()
    if digest(home/"shift01.jsonl")!=PRIOR:
        raise ValueError("Earlier price verification changed")
    archived=lines(home/"shift01.jsonl")
    if list(map(identity,archived))!=list(schedule(menus,difference(home))):
        raise ValueError("Unexpected initial run")
    data={identity(v):v for v in archived}
    table=prices(home)
    todo=[]
    for i,k in enumerate(positions(menus)):
        mode="local"
        cell=k[0],mode
        if table["after"][cell]["width"]==table["bound"][cell]["width"]:
            continue
        for name in (("after","bound") if i%2==0 else ("bound","after")):
            q=k+(mode,name)
            if q not in data:
                todo.append(q)
    return menus,table,data,todo


def run(home,path,resume):
    menus,_,_,todo=jobs(home)
    done=lines(path) if resume else []
    if list(map(identity,done))!=todo[:len(done)]:
        raise ValueError("Different application")
    if len(done)<len(todo):
        with path.open("a" if resume else "x") as out:
            for job in todo[len(done):]:
                n,mode,name=job[0],job[-2],job[-1]
                src,pose,flags,program=plan(menus[n]["off"],mode)
                observed=launch((src,pose,dict(flags,all_backup_time=name!="bound"),program),
                               job[:-2]+(name,))
                print(json.dumps(dict(observed,mode=mode,version=name),allow_nan=False),file=out,flush=True)
    more=lines(path)
    print(digest(path),len(more),sum(v["complete"] for v in more),sum(v.get("clipped",0) for v in more),
          sum(v.get("G",0) for v in more))


def joined(home,path):
    _,table,data,todo=jobs(home)
    more=lines(path)
    if list(map(identity,more))!=todo:
        raise ValueError("Changed extra assignments")
    data.update({identity(v):v for v in more})
    receipt={}
    views={}
    for k,r in data.items():
        n,m,f,t,a,mode,version=k
        width=int(table[version][n,mode]["width"])
        if (r["actual_requests"] or r.get("missing") or r.get("thin") or not r["complete"]
           or r["clipped"] or r["width"]!=width or r["G"] or r["legs"][-1]!="H" or
           r["elapsed"]>720 or r["travel"]>240 or r["calls"]>14 or not r["reviewed"] or
           mode=="stopped" and (r["P"] or r["pending_actions"])):
            raise ValueError(("Unverified intervention",k))
        prefix_check(r,views.setdefault((mode,version),{}))
        facts=sorted(v for group in r["observed"] for v in group),r.get("reported")
        if receipt.setdefault(k[:-2],facts)!=facts:
            raise ValueError("Changed report")
    return data,table


def summarize(data,table):
    w=design()
    for n,mode in table["bound"]:
        for old,new in (("before","after"),("after","bound")):
            if table[old][n,mode]["width"]==table[new][n,mode]["width"]:
                continue
            cells=[k[:-1] for k in data if (k[0],k[-2:])==(n,(mode,new))]
            clocks=sorted({k[3] for k in cells})
            if len(clocks)!=5:
                raise ValueError("Incomplete comparison")
            for t in ["all"]+clocks:
                q=[x for x in cells if t=="all" or x[3]==t]
                def avg(fn):
                    return sum(w[n].count(x[1])*fn(x) for x in q)/sum(w[n].count(x[1]) for x in q)
                def cost(group,name):
                    return avg(lambda x:data[x+(group,)][name])
                def diff(name):
                    return cost(old,name)-cost(new,name)
                yield dict(task=n,mode=mode,prior=old,current=new,clock=t,cases=len(q),
                     width_before=cost(old,"width"),width_after=cost(new,"width"),
                     time_before=cost(old,"elapsed"),time_after=cost(new,"elapsed"),
                     saving=diff("elapsed"),waiting=diff("wait"),questions=diff("calls"),
                     flight=diff("travel"),first_p=cost(old,"P"),last_p=cost(new,"P"),
                     used_old=cost(old,"used"),used_new=cost(new,"used"),
                     other=cost(new,"G"),overhead=cost(new,"cpu_ms"),
                     attempts=sum(data[x+(new,)]["actual_requests"] for x in q),
                     faster=sum(data[x+(new,)]["elapsed"]+.05<data[x+(old,)]["elapsed"] for x in q))


def analyze(home,path,prefix):
    data,table=joined(home,path)
    rows=list(summarize(data,table))
    save(prefix,"EFFECTS",rows)
    for row in rows:
        if row["clock"]=="all":
            print(row["task"],row["mode"],row["current"],row["cases"],round(row["saving"],3),
                  row["faster"],row["questions"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--report",type=Path)
    cmd=parser.parse_args()
    if cmd.report:
        analyze(cmd.path.parent,cmd.path,cmd.report)
    else:
        run(cmd.path.parent,cmd.path,cmd.resume)
