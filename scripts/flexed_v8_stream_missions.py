"""Only new first-choice contrasts. The sealed comparisons are never replayed."""
from argparse import ArgumentParser
import json
from collections import Counter
from pathlib import Path
from scripts.flexed_v8_duty_effect import filled,price,GROUPS
from scripts.flexed_v8_history_flow import (installed,one,jobs,key,paired,read,check,EXISTING,plans,
                                          summary,aggregate,lines,digest)
from scripts.flexed_v8_stream_sources import panels,pricing,save

HOME=Path("outputs/flexed-v8")
PAST={
 "flow":(HOME/"repaired-reference-01/flow02.jsonl",
         "c5b9716dfe34fddef65c061c444bbfd5e2827bb8c7f232da115964f5c5f648a4"),
 "duty":(HOME/"duty-01/study01.jsonl",
         "9ef3761b034d52c686c0033d301569b9938206a88ba5c7dee29aba8e2801a80d")}
FLAGS=dict(prove_duties=True,reference_stress=True,count_matched_tail=True,worst_tail_fallback=True)


def decide(banks,times):
    out=[]
    for n in GROUPS:
        for name,bank in banks.items():
            audit={}
            def inspect(v,args):
                p,_,schema,c,*_=args
                audit.update(order=" ".join(p.order),field=schema.name(p.order[0]),
                             limited="first_streams" in c.prior)
            answer=price(n,bank,times,flags=FLAGS,inspect=inspect)
            if answer["width"]==4 and not answer["checks"]:
                raise ValueError("Uncertified width")
            out.append(dict(task=n,view=name,**answer,**audit))
    return out


def contrasts(table):
    widths={(v["task"],v["view"]):v["width"] for v in table}
    selected={n for n in GROUPS if widths[n,"strict"]!=widths[n,"new"]}
    if selected!={81,82,83,87}:
        raise ValueError("Unexpected first choice")
    return selected


def prepare():
    _,banks,_=panels()
    banks=pricing(banks)
    params=filled()
    decisions=decide(banks,params[1])
    params[0]=banks["strict"]
    changed=contrasts(decisions)
    configs={}
    for n in GROUPS:
        data,stops,opt,programs=installed(n,params)
        if not data[1].get("first_streams"):
            raise ValueError("Uninstalled reference series")
        configs[n]=(data,stops,dict(opt,**FLAGS),programs)
    selected=[k for k in jobs(configs) if k[0] in changed and k[-1]=="automatic"]
    return decisions,configs,selected


def run(path,resume):
    decisions,configs,selected=prepare()
    done=lines(path) if resume else []
    if [key(r) for r in done]!=selected[:len(done)] or len(selected)!=310:
        raise ValueError("Unregistered or repeated mission")
    if len(done)<len(selected):
        with path.open("a" if resume else "x") as f:
            for n,m,g,t,a in selected[len(done):]:
                try:
                    v=one(configs[n],m,g,t,a)
                except (ValueError,AssertionError,RuntimeError,KeyError,TimeoutError) as exc:
                    v=dict(mask=m,phase=t,complete=False,reason=type(exc).__name__,error=str(exc)[:150])
                print(json.dumps(dict(v,task=n,fixture=g,arm=a,actual_requests=0),
                                 allow_nan=False),file=f,flush=True)
    data=lines(path)
    print(len(data),digest(path),Counter((q["task"],q["complete"],q.get("width")) for q in data))
    print("clips",sum(q.get("clipped",0) for q in data))


def archive(name):
    p,sha=PAST[name]
    if digest(p)!=sha:
        raise ValueError("Changed earlier experiment")
    return lines(p)


def panels_of_results(path,decisions,expected):
    old=read(EXISTING,plans())
    check(old)
    base=paired(old,archive("flow"))
    duty=archive("duty")
    after=paired({k:r for k,r in old.items() if k[0] in (81,83,87)},
                  [v for v in duty if v["treatment"]=="new"])
    new=dict(base)
    new.update(after)
    raw=lines(path)
    if [key(v) for v in raw]!=expected or any(v["actual_requests"] for v in raw):
        raise ValueError("Wrong execution or unexpected new model use")
    active=contrasts(decisions)
    strict=dict(new)
    strict.update(paired({k:r for k,r in old.items() if k[0] in active},raw,first=True))
    widths={(v["task"],v["view"]):v["width"] for v in decisions}
    groups={"old":base,"new":new,"strict":strict}
    for label,records in groups.items():
        if len(records)!=490 or any(not r["clipped"] and r["width"]!=widths[n,label]
            for (n,*_),r in records.items()):
            raise ValueError("Changed assignment")
    return old,groups


def analyze(path,prefix):
    decisions,_,jobs=prepare()
    base,versions=panels_of_results(path,decisions,jobs)
    tasks=[]
    total=[]
    for name,run in versions.items():
        table=list(summary(base,run))
        tasks.extend(dict(scenario=name,**q) for q in table)
        total.extend(dict(scenario=name,**q) for q in aggregate(table))
    for tag,data in (("ORDER",decisions),("TASKS",tasks),("TOTAL",total)):
        save(prefix,tag,data)
    for row in total:
        if row["clock"]=="all":
            print(row["scenario"],*(round(row[k],4) for k in
                  ("updated","wait","requests","vs_srdrone","vs_typefly","vs_strong","vs_whole")))
    print(digest(path))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("path",type=Path)
    a.add_argument("--resume",action="store_true")
    a.add_argument("--report",type=Path)
    opt=a.parse_args()
    if opt.report:
        analyze(opt.path,opt.report)
    else:
        run(opt.path,opt.resume)
