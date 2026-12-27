"""Sensitivity of a decision to the prior observations used for release frequency."""
from argparse import ArgumentParser
from pathlib import Path
import json
from collections import Counter
from scripts.flexed_v8_branch_trials import (programs,positions,launch,lines,key,digest,
                                               agenda,save)

ORIGINAL="32cef4d10a2cbe338f50160fe57199d650f1515956016b7fd9f5e5cc38ac2817"


def logged(path,menus,*,seal=True):
    if seal and digest(path)!=ORIGINAL:
        raise ValueError("Expected an immutable first pass")
    items=lines(path)
    if [key(v)+(v["change"],) for v in items]!=list(agenda(menus)):
        raise ValueError("Incomplete registered assignment")
    return {key(v)+(v["change"],):v for v in items}


def signature(config,observations):
    model=config[0][1].get("last_reading")
    if not model:
        return ("off",None)
    return model.forecast.method,model.forecast.probability(observations)


def calls(menus):
    """The estimator consumes just the previous primary Boolean reports.

    At the same position, reuse a previously scheduled run iff every bit
    of both the effective prediction and the method tag agrees. Never
    pool the underlying service, layout or time coordinates of a test.
    """
    mapping={}
    unique=[]
    for k in positions(menus):
        n,m,f,t,a=k
        settings=menus[n]
        if "on" not in settings or t=="no-window":
            continue
        known=tuple(z=="1" for z in m[:-1])
        if not any(known):
            continue
        first={}
        for name,params in settings.items():
            sig=signature(params,known)
            target=first.setdefault(sig,name)
            if target==name:
                unique.append(k+(name,))
            mapping[k+(name,)]=(target,*sig)
    return mapping,unique


def execute(path,resume,seal=True):
    templates,_=programs()
    original=logged(path.with_name("branch01.jsonl"),templates,seal=seal)
    ref,requested=calls(templates)
    if any(k[:-1]+("off",) not in original for k in requested):
        raise ValueError("Unpaired scenario")
    print("Assigned",len(ref),"distinct",len(requested),flush=True)
    prior=lines(path) if resume else []
    if [key(v)+(v["change"],) for v in prior]!=requested[:len(prior)]:
        raise ValueError("Previous line is not the same experiment")
    if len(prior)<len(requested):
        with path.open("a" if resume else "x") as out:
            for job in requested[len(prior):]:
                r=launch(templates[job[0]][job[-1]],job)
                print(json.dumps(r,allow_nan=False),file=out,flush=True)
    rows=lines(path)
    print(len(rows),digest(path),Counter((r["task"],r["complete"],bool(r["last"])) for r in rows))
    print("limit",sum(r.get("clipped",0) for r in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--unsealed",action="store_true")
    args=p.parse_args()
    execute(args.path,args.resume,not args.unsealed)
