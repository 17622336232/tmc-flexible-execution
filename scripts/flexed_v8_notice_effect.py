"""Did a change of the receiver's historical semantics change *delivered* work?

Consume the complete pre-cohort bank. Do not hand a preferred width to
the scheduler. Reuse the same public masks and all unchanged controls.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import json

from scripts.flexed_v8_notice_history import history,changes,priced,filled,save
from scripts.flexed_v8_mixed_compare import problem
from scripts.flexed_v8_bundle_control import one,PHASES,design
from scripts.flexed_v8_bundle_results import check,read,key,lines,plans,panel

EXISTING=Path("outputs/flexed-v8/bundle-01/trial01.jsonl")


def select(pairs):
    # Recompute only a forward change of the initial decision. Never
    # consult the optimistic rows as evidence for a new action.
    a={(r["stage"],r["task"],r["receiver"]):r for r in pairs if r["forward"]}
    for stage,n,s in a:
        if s=="checked" and a[stage,n,s]["width"]!=a[stage,n,"archived"]["width"]:
            yield stage,n


def run(chosen,stages,rev,old,path):
    cache=filled()
    with path.open("x") as out:
        for stage,n in chosen:
            cache[0]=changes(dict(stages)[stage],rev,"checked")
            (cfg,h,proposal,calendar),stops,opts,programs=problem(n,cache)
            params=((cfg,h,proposal,calendar),stops,dict(opts,verify_remaining=True),programs)
            for k in old:
                i,m,f,t,arm=k
                if i!=n or arm!="automatic":
                    continue
                r=one(params,m,f,t,arm)
                print(json.dumps(dict(r,task=n,arm=arm,fixture=f,stage=stage),allow_nan=False),file=out,flush=True)


def checked(chosen,old,new):
    required={(s,k) for s,n in chosen for k in old if k[0]==n and k[4]=="automatic"}
    if len(new)!=len(required) or {(q["stage"],key(q)) for q in new}!=required:
        raise ValueError("Incomplete changed-action controls")
    rows=[]
    dist=design()
    for r in new:
        k=key(r)
        n,m,f,t,_=k
        a=old[k]
        if (r["stage"]!="archive" or r["width"]!=4 or r["first"]["why"]!="paired-bound" or
                not r["complete"] or not r["reviewed"] or r["thin"] or r["missing"] or r["clipped"] or
                r["reported"]!=a["reported"] or r["fields"]!=a["fields"] or r["legs"][-1]!="H"
                or r["calls"]!=a["calls"]-3 or r["observed"][0]!=["S1","S2","S3","S4"]):
            raise ValueError(("Incomplete or unforeseen change",k))
        fixed=panel(old,k[:4],"whole")
        q=lambda label:panel(old,k[:4],label)["elapsed"]
        rows.append(dict(task=n,clock=t,mask=m,fixture=f,mass=dist[n].count(m),
                added_reads=r["fields"]-a["fields"],calls=r["calls"],old=a["elapsed"],new=r["elapsed"],
                wait_before=a["wait"],wait_after=r["wait"],saving=a["elapsed"]-r["elapsed"],
                movement_saved=a["travel"]-r["travel"],flight=r["action"],used=r["used"],
                first_P=r["P"],same_program=bool(r["legs"]==fixed["legs"] and
                    r["observed"]==fixed["observed"] and r["pending_actions"]==fixed["pending_actions"]),
                vs_simple=fixed["elapsed"]-r["elapsed"],vs_srdrone=q("srdrone")-r["elapsed"],
                vs_strong=q("reverse-srdrone")-r["elapsed"],vs_typefly=q("typefly")-r["elapsed"]))
    return rows


def totals(rows):
    for n in sorted({r["task"] for r in rows}):
        for t in ("all",*PHASES):
            group=[r for r in rows if r["task"]==n and t in ("all",r["clock"])]
            def avg(k):
                return sum(r["mass"]*r[k] for r in group)/sum(r["mass"] for r in group)
            yield dict(task=n,clock=t,cells=len(group),**{k:avg(k) for k in (
              "old","new","saving","wait_before","wait_after","movement_saved","calls",
              "first_P","used","same_program","vs_simple","vs_srdrone","vs_strong","vs_typefly")})


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    stages,tables,_=history()
    chosen=list(select(priced(stages,tables)))
    print("Forward changes",chosen,flush=True)
    old=read(EXISTING,plans())
    check(old)
    path=args.prefix.with_suffix(".jsonl")
    if not args.read:
        run(chosen,stages,tables,old,path)
    effects=checked(chosen,old,lines(path))
    save(args.prefix,"ARMS",effects)
    save(args.prefix,"TOTAL",totals(effects))
    print(len(effects),"complete")
