"""Pair interventions at observed prefixes, keeping retrospective prices out."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean

from research.flexed_v8.release_count import FAMILIES,estimate,squared
from scripts.flexed_v8_custody_prior import training,layout,role,instruction
from scripts.flexed_v8_custody_forecast import ACTIVE,jobs,verify
from scripts.flexed_v8_custody_results import (CASES,live,archive,lines,digest,visible,
                                                PAPERS,summary,cost)
from scripts.flexed_v8_context_measure import save
from scripts.flexed_v8_retained_record import history

FORECAST="4230b6e7efec03badc42a356260f1961c8c751ccfde20bda10f512ce18c7f8d4"


def pattern(n,i):
    camera=role(n)
    field=camera.name("S1")
    obs=layout(i,instruction(camera),field)["readings"]
    return tuple(not x if field=="reading" else camera.matches(x) for x in obs)


def loss_rows():
    for n,future in product(CASES,(False,True)):
        model,_,scores,entries=training(n,future)
        if model is None:
            continue
        rows=[pattern(n,k["source"]) for k in entries if k["state"]=="complete"]
        if tuple(map(sum,rows))!=model.counts:
            raise ValueError("Reconstructed trial differs")
        for method in FAMILIES:
            cv=[squared(estimate(rows[:i]+rows[i+1:],method),row) for i,row in enumerate(rows)]
            values=list(map(mean,zip(*cv)))
            if abs(mean(values)-scores[method])>1.e-10:
                raise ValueError("Historical losses inconsistent")
            yield dict(task=n,future=future,layouts=len(rows),model=method,used=method==model.method,
                       average=mean(values),**{"S%d"%(j+1):v for j,v in enumerate(values)})


def compare(home,seal=True):
    base=archive(home)
    data=home/"forecast01.jsonl"
    if seal and digest(data)!=FORECAST:
        raise ValueError("Use --fresh for an independent reproduction")
    rows=lines(data)
    if [(u["task"],u["sign"],u["phase"]) for u in rows]!=jobs():
        raise ValueError("Not the complete set of historical positions")
    for k,s,c in product(CASES,(0,1),live.PHASES):
        base[k,s,c,"updated"]=base[k,s,c,"recorded"]
    for u in rows:
        verify(u)
        base[u["task"],u["sign"],u["phase"],"updated"]=u
    return base


def pairs(vals):
    for n,t in product(CASES,live.PHASES):
        a,b=[vals[n,s,t,"updated"] for s in (0,1)]
        for s,u in enumerate((a,b)):
            r=vals[n,s,t,"recorded"]
            q=(u.get("predictions") or [{}])[0]
            matched=a.get("complete") and b.get("complete") and a["moves"]==b["moves"]
            def identified(e):
                return [(j["at"],j["available"],j["conditions"]) for j in e["attempts"]]
            yield dict(task=n,clock=t,sign=s,computed=u is not r,complete=u["complete"],
                  same_actual_footprint=matched and identified(a)==identified(b),
                  same_decision=a.get("choices")==b.get("choices"),
                  original=" ".join(r["choices"]),changed=" ".join(u.get("choices",[])),
                  action=" ".join(u.get("moves",[])),prior=q.get("empirical"),p=q.get("conditional"),
                  at_age=q.get("surviving"),rate=q.get("effect"),gain_local=q.get("gain_local"),
                  gain_known=q.get("gain_known"),same_flight=u.get("motions")==r["motions"],
                  same_order=u.get("goals")==r["goals"],same_photos=u.get("shots")==r["shots"],
                  same_timely=u.get("timely")==r["timely"],same_used=u.get("used")==r["used"],
                  saving=cost(r)-cost(u),wait=r["wait"]-u["wait"] if u["complete"] else None,
                  cpu_delta_ms=u["cpu_ms"]-r["cpu_ms"] if u["complete"] else None,ms=q.get("ms"))


def scores(vals):
    # The held-out labels are reconstructed from authorized, accepted reports
    # only after the intervention file has been closed.
    actual={z["group"]:z["later"] for z in history()[0]}
    for n in CASES:
        model,note,_,_=training(n)
        if model is None:
            continue
        v=[vals[n,s,t,"updated"] for s,t in product((0,1),ACTIVE)]
        q=[r["predictions"][0] for r in v if r["complete"] and r["predictions"]]
        known=tuple(c=="1" for c in visible(n))
        rate=model.probability(known)
        if not q or len({b.get("empirical") for b in q})!=1 or any(
                abs(b["conditional"]-rate)>1.e-9 for b in q):
            raise ValueError("Not a supported forecast at the same history")
        row=dict(task=n,field=note["field"],estimate=model.method,models=len(q),
                 released=sum(known),actual=actual[n])
        for k,x in (("empirical",q[0]["empirical"]),("marginal",model.marginal),("update",rate)):
            row[k]=x
            row[k+"_loss"]=(x-actual[n])**2
        yield row


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("home",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--fresh",action="store_true")
    opt=parser.parse_args()
    vals=compare(opt.home,not opt.fresh)
    pos=list(pairs(vals))
    tests=list(scores(vals))
    main=list(summary(vals,("recorded","updated","known-first","local",*PAPERS)))
    for label,table in (("ERRORS",tests),("COST",main),("PAIRS",pos),("CV",list(loss_rows()))):
        save(opt.out,label,table)
    for name in ("empirical","marginal","update"):
        print(name,mean(v[name+"_loss"] for v in tests))
    entries=[p for p in pos if p["computed"]]
    print(len(entries),{k:sum(r[k] for r in entries) for k in entries[0] if k.startswith("same_")})
    print("deltas",[(k,mean(v[k] for v in entries),max(v[k] for v in entries))
                    for k in ("ms","cpu_delta_ms","saving")])
    for r in main:
        if r["task"]=="main" and r["method"] in ("recorded","updated"):
            print(r["panel"],r["method"],r["capped"],r["wait"])
