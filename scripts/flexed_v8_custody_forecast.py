"""Price in the signed decision loop, separating chronological and prospective use."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json

from scripts.flexed_v8_custody_control import CASES,live,execute,digest,lines
from scripts.flexed_v8_custody_prior import role,training
from scripts.flexed_v8_custody_missions import verify
from scripts.flexed_v8_retained_record import save
from research.flexed_v8.release_count import LastReading
from research.flexed_v8.observed_work import ObservedWork

ACTIVE=tuple(k for k in live.PHASES if k!="no-window")


def fitted(n,future):
    forecast=training(n,future)[0]
    if forecast is not None:
        return LastReading(role(n),("S1","S2","S3","S4"),forecast)


def summary(quote):
    memo=quote.get("next_read",{})
    def best(which):
        scores=quote.get("scores",{})
        feasible=[r["gain_s"] for k,r in scores.items() if k.startswith(which) and "gain_s" in r]
        return max(feasible) if feasible else None
    return dict(chosen=quote["selected"],why=quote["why"],effect=quote.get("count_update",""),
             empirical=memo.get("prior"),conditional=memo.get("conditioned"),
             surviving=memo.get("surviving"),support=quote.get("blocks"),
             gain_local=best("P-"),gain_known=best("G-"),ms=1000*quote["compute_s"])


class Quoted(Exception):
    pass


def prospective(n,t):
    """No result from the pending job needed, no future costs estimated from it."""
    result={}
    policy=fitted(n,True)
    old=ObservedWork.quote
    def install(stack,r):
        def quote(work,known,frame,signal,stored=()):
            value,expires=old(work,known,frame,signal,stored)
            if work.group==work.plan.order[-1:] and set(work.plan.order[:-1])==set(known) and not stored:
                result.update(summary(value))
                result["visible"]=sum(known.values())
                raise Quoted()
            return value,expires
        stack.enter_context(patch.object(ObservedWork,"quote",quote))
    try:
        execute(n,0,t,"recorded",forecast=policy,observe=install)
    except Quoted:
        pass
    if not result:
        raise ValueError("Missing prospective decision")
    return dict(task=n,clock=t,**result)


def predictions():
    estimates=[]
    audits=[]
    for future,n in product((False,True),CASES):
        forecast,detail,cv,audit=training(n,future)
        estimates.append(dict(detail,**{"cv_"+k:cv.get(k) for k in ("pooled","positive","position","total")}))
        audits+=audit
    return estimates,audits


def dated(n,s,t):
    queries=[]
    def inspect(body,cam,report,events,record):
        for e in events:
            if e.get("stage")=="pending" and e["incumbent"]["group"]==["S4"]:
                queries.append(summary(e))
    forecast=fitted(n,False)
    if forecast is None:
        raise ValueError("An unsupported intervention would duplicate a sealed program")
    try:
        r=execute(n,s,t,"recorded",inspect=inspect,forecast=forecast)
        verify(r)
        return dict(r,predictions=queries)
    except (RuntimeError,KeyError,AssertionError,ValueError,TimeoutError) as e:
        return dict(task=n,phase=t,sign=s,complete=False,error=type(e).__name__,reason=str(e)[:120])


def jobs():
    return [(n,s,t) for n in CASES if fitted(n,False) is not None for s,t in product((0,1),ACTIVE)]


def records(path,resume):
    scheduled=jobs()
    done=lines(path) if resume else []
    if [(r["task"],r["sign"],r["phase"]) for r in done]!=scheduled[:len(done)]:
        raise ValueError("Prior schedule changed")
    if len(done)<len(scheduled):
        with path.open("a" if resume else "x") as out:
            for task in scheduled[len(done):]:
                print(json.dumps(dated(*task),allow_nan=False),file=out,flush=True)
    rows=lines(path)
    print(len(rows),digest(path),sum(r["complete"] for r in rows),
          sum(r.get("clipped",0) for r in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--prospective",action="store_true")
    opt=p.parse_args()
    if opt.prospective:
        estimates,history=predictions()
        for label,table in (("MODEL",estimates),("SUPPORT",history)):
            if not opt.path.with_name(opt.path.name+"_"+label+".csv").exists():
                save(opt.path,label,table)
        inquiry=[prospective(n,t) for n,t in product(CASES,ACTIVE)]
        save(opt.path,"PRICES",inquiry)
        for q in inquiry:
            if q["clock"]=="ordinary":
                print(q)
    else:
        records(opt.path,opt.resume)
