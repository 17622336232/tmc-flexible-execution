"""A gate based on the observed release count and an exact computational check."""
from argparse import ArgumentParser
from collections import Counter
from math import inf
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
from research.flexed_v8 import material_execution as observed
from research.flexed_v8.mobile import Costs
from scripts.flexed_v8_eligible import (setups,grid,run,key,lines,digest,save,mean)
from research.flexed_v8.release_count import represented,prepare_policy

SEAL="688d61bb30ad02c5c0eec85b0a5f0d6a02ab9826df53ce4e076753fba27b946b"
LOCK="3c6e206fa0157c8ea781119462905279f48a32b8fc47673ecfcd7f8b0149e3bf"
FAST=dict(compact_balance=True,local_reduction=True)


def original(home):
    if digest(Path("docs/FLEXED_V8_WITNESS_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed protocol")
    setups0,_,_=setups()
    data=home/"active01.jsonl"
    if digest(data)!=SEAL:
        raise ValueError("Different initial positions")
    items=lines(data)
    if ([key(v) for v in items]!=list(grid(setups0)) or any(v["actual_requests"] for v in items)):
        raise ValueError("Missing result or extra service")
    return setups0,{key(v):v for v in items}


def enabled(config,guard):
    (settings,h,first,times),stops,flags,papers=config
    return ((settings,dict(h,rolling_neighbors=True),first,times),stops,
            dict(flags,require_count_witness=guard,**FAST),papers)


def serving(config):
    """Use the same entry as a newly commissioned robot, prior to launch."""
    from scripts.flexed_v8_branch_trials import observations,ORDER,controls
    (settings,h,first,times),stops,flags,papers=config
    schema=controls(settings)["inspection"]
    history,options,_=prepare_policy(schema,ORDER,observations(schema,87),h,flags)
    return (settings,history,first,times),stops,options,papers


def assignment(menus):
    for i,(n,m,g,f,label) in enumerate(x for x in grid(menus) if x[-1]=="eligible"):
        cfg=menus[n][label]
        model=cfg[0][1].get("last_reading")
        prior=tuple(v=="1" for v in m[:-1])
        affected=model and model.forecast.method=="total" and any(prior) and not represented(model.forecast,prior)
        sequence=("quick","checked") if affected else ("quick",)
        for name in sequence[::1 if not i%2 else -1]:
            yield n,m,g,f,name


def missions(path,resume):
    menus,_=original(path.parent)
    todo=list(assignment(menus))
    deployed={n:serving(variants["unconditioned"]) for n,variants in menus.items()}
    if any(deployed[n]!=enabled(variants["eligible"],True) for n,variants in menus.items()):
        raise ValueError("The deployment and held arithmetic test differ")
    done=lines(path) if resume else []
    if list(map(key,done))!=todo[:len(done)]:
        raise ValueError("Unexpected intervention")
    if len(done)<len(todo):
        with path.open("a" if resume else "x") as f:
            for job in todo[len(done):]:
                name=job[-1]
                params=deployed[job[0]] if name=="checked" else enabled(menus[job[0]]["eligible"],False)
                r=run(job,{name:params},None)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    data=lines(path)
    print("cells",len(data),digest(path),Counter((r["task"],r["complete"],r.get("clipped")) for r in data))


def fresh(current,fast):
    h=Costs(current.goals,dict(current.prior,rolling_neighbors=fast))
    for name in ("legs","home","fresh_front","previous_legs","shots"):
        setattr(h,name,list(getattr(current,name)))
    h.initial_legs=current.initial_legs
    return h


def normalize(v):
    if isinstance(v,dict):
        return {k:normalize(x) for k,x in v.items() if k!="compute_s"}
    if isinstance(v,(list,tuple)):
        return tuple(normalize(x) for x in v)
    return v


def arithmetic(home):
    """Compare full proof objects, scores and decisions without dispatching a lookup."""
    menus,_=original(home)
    real=observed.select
    count=0
    for n in sorted(menus):
        cfg=menus[n]["eligible"]
        for m in ("0000","0100","1011","1111"):
            for flip in (0,1):
                known=[]
                def copy(plan,facts,later,frame,s,c,o,age,allowed,**kwargs):
                    known.append(((plan,dict(facts),later,frame,s),(fresh(c,False),fresh(c,True)),
                                  dict(o),age,tuple(allowed),dict(kwargs,until=inf)))
                    return real(plan,facts,later,frame,s,c,o,age,allowed,**kwargs)
                fix="0101" if controls_d(cfg) else ""
                with patch.object(observed,"select",copy):
                    schedule=run((n,m,fix,flip,"eligible"),menus[n],None)
                if not schedule["complete"]:
                    raise ValueError("Different arithmetic trial")
                for args,both,opt,age,allowed,kw in known:
                    reports={}
                    for fast in ((False,True) if count%2==0 else (True,False)):
                        options=dict(opt,**FAST) if fast else opt
                        start=perf_counter()
                        value=real(*args,both[int(fast)],options,age,set(allowed),**kw)
                        reports[fast]=(normalize(value),1000*(perf_counter()-start))
                    before,s=reports[False]
                    after,t=reports[True]
                    count+=1
                    yield dict(task=n,state=count,at=args[3].at,
                        known=len(args[1]),programs=len(before["scores"]),equal=before==after,
                        same_selection=before["selected"]==after["selected"],ms=s,reduced_ms=t)


def controls_d(cfg):
    from scripts.flexed_v8_live_slots import controls
    return controls(cfg[0][0])["inspection"].name("D1")=="extinguisher_present"


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--calculate",action="store_true")
    p.add_argument("--resume",action="store_true")
    opt=p.parse_args()
    if opt.calculate:
        z=list(arithmetic(opt.path.parent))
        save(opt.path,"CALC",z)
        print(len(z),sum(x["equal"] for x in z),mean(x["ms"] for x in z),mean(x["reduced_ms"] for x in z))
    else:
        missions(opt.path,opt.resume)
