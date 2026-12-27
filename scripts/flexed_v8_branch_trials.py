"""Deploy the same learned release policy on future whole-program controls."""
from argparse import ArgumentParser
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
import json

from research.flexed_v8.release_count import fit,LastReading
from scripts.flexed_v8_custody_prior import observations
from scripts.flexed_v8_custody_forecast import summary
from scripts.flexed_v8_forward_history import frozen,price,FLAGS,GROUPS,filled,save
from scripts.flexed_v8_history_flow import installed,lines,key,digest,jobs
from scripts.flexed_v8_bundle_control import execute,sensor,Camera,Instrument
from scripts.flexed_v8_mixed_compare import controls

LOCK="f4cc1f1b774ce53801802f65362942767f7c153c973959ab577900fd3cf240d9"
FIRST=dict(FLAGS,order_safe=True)
ORDER=("S1","S2","S3","S4")


def deploy(spec,records,drop=None):
    if drop is not None and drop not in {i for i,_ in records}:
        raise ValueError("Unknown trial")
    trained,_=fit([(i,x) for i,x in records if i!=drop])
    return LastReading(spec,ORDER,trained) if trained else None


def apply(params,model):
    (cfg,h,offer,clocks),stops,options,programs=params
    if model is not None:
        h=dict(h,last_reading=model)
    return (cfg,h,offer,clocks),stops,dict(options,last_reading=model is not None),programs


@lru_cache(None)
def programs():
    if digest(Path("docs/FLEXED_V8_BRANCH_PROTOCOL.md"))!=LOCK:
        raise ValueError("Changed registration")
    configs=filled()
    configs[0]=frozen(87)[0]
    programs={}
    proposals=[]
    for n in GROUPS:
        src,stops,options,papers=installed(n,configs)
        spec=controls(src[0])["inspection"]
        base=src,stops,dict(options,**FIRST),papers
        proposal=price(n,configs[0],configs[1],flags=FIRST)
        samples=observations(spec,87)
        forecast=deploy(spec,samples)
        eligible=bool(forecast and proposal["width"]==1)
        proposals.append(dict(task=n,eligible=eligible,history=len(samples),
            model=forecast.forecast.method if forecast else "none",**proposal))
        detail={"off":apply(base,None)}
        if eligible:
            detail.update(on=apply(base,forecast))
            for group,_ in samples:
                alternative=deploy(spec,samples,group)
                if alternative is None:
                    continue
                detail["without-"+group]=apply(base,alternative)
        programs[n]=detail
    return programs,proposals


def positions(program):
    return [r for r in jobs({n:v["off"] for n,v in program.items()}) if r[-1]=="automatic"]


def agenda(program):
    cells=positions(program)
    if len(cells)!=490:
        raise ValueError("Incomplete grid")
    for j,(n,m,f,t,arm) in enumerate(cells):
        if "on" not in program[n]:
            continue
        for label in (("off","on") if j%2==0 else ("on","off")):
            yield n,m,f,t,arm,label


def launch(params,job,install=None):
    n,mask,fix,t,arm,label=job
    audit={}
    info=[]
    def setup(stack,robot):
        old=robot.log
        def log(kind,**kwargs):
            if (kwargs.get("stage") in ("pending","after-shutter") and
                    tuple(kwargs.get("incumbent",{}).get("group",()))==("S4",)):
                d=kwargs["incumbent"]
                info.append(dict(stage=kwargs["stage"],visible=dict(d["visible"]),delayed=d["delayed"],
                                 **summary(kwargs)))
            return old(kind,**kwargs)
        stack.enter_context(patch.object(robot,"log",log))
        if install:
            install(stack,robot)
    try:
        a,b=(sensor(c,mask,fix,audit) for c in (Camera,Instrument))
        r=execute(params,mask,t,arm,extra=dict(initial_pair=True),camera=a,instrument=b,install=setup)
        if r["complete"] and (not audit.get("reviewed") or
                       r.get("asked",audit["observed"])!=audit["observed"]):
            raise ValueError("Invalid exposure")
    except (RuntimeError,AssertionError,TimeoutError,ValueError,KeyError) as e:
        r=dict(mask=mask,phase=t,complete=False,reason=type(e).__name__,error=str(e)[:200])
    return dict(r,**audit,task=n,fixture=fix,arm=arm,actual_requests=0,change=label,last=info)


def run(path,resume):
    menus,quotes=programs()
    for q in quotes:
        print(q["task"],q["model"],q["history"],q["width"],q["eligible"],flush=True)
    if not path.with_name(path.stem+"_FIRST.csv").exists():
        save(path.with_suffix(""),"FIRST",quotes)
    todo=list(agenda(menus))
    prior=lines(path) if resume else []
    if [key(v)+(v["change"],) for v in prior]!=todo[:len(prior)]:
        raise ValueError("Unexpected prefix")
    if len(prior)<len(todo):
        with path.open("a" if resume else "x") as f:
            for j in todo[len(prior):]:
                r=launch(menus[j[0]][j[-1]],j)
                print(json.dumps(r,allow_nan=False),file=f,flush=True)
    data=lines(path)
    print(len(data),sum(x["complete"] for x in data),sum(x.get("clipped",0) for x in data),digest(path))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("record",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    run(args.record,args.resume)
