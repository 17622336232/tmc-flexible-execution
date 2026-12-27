"""One matched seven-task experiment on the unified V8 policy."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
from unittest.mock import patch

from research.flexed_v8.development import REMOVAL,COMMON
from research.flexed_v8.filter_proof import verify
from research.flexed_v8.mobile_execution import RowRobot
from scripts import flexed_v8_mixed_compare as simulator
from scripts.flexed_v8_integrated import parameters,GROUPS,current,SimulatedOpening,lines,digest
from scripts.flexed_v8_bundle_control import (Camera,Instrument,PHASES,design,CAMPUS,
                                             FIXTURES,engine,sensor,execute)

PAPERS=("srdrone","typefly")


@lru_cache(None)
def signal(n):
    return SimulatedOpening(current(n))


def jobs():
    support=design()
    params=parameters()
    for n in GROUPS:
        arms=tuple(REMOVAL)+tuple(params[n][5])
        fixtures=FIXTURES if n in CAMPUS else ("",)
        scenarios=product(sorted(set(support[n])),fixtures,PHASES)
        for j,(mask,f,t) in enumerate(scenarios):
            for k in range(len(arms)):
                yield n,mask,f,t,arms[(j+k)%len(arms)]


def identity(v):
    return tuple(v[k] for k in ("task","mask","fixture","phase","arm"))


def trial(job,interpreter,*,observe=None,table=None):
    n,m,f,t,arm=job
    cfg,menus,offer,clock,stops,papers=(parameters() if table is None else table)[n]
    role=arm.split("-")[-1] if arm in papers else arm
    entry=menus[role]
    params=(cfg,entry.history,offer,clock),stops,dict(entry.settings["policy"]),papers
    measured={}
    proof={}
    actions=[]
    def configure(stack,robot):
        log=robot.log
        def record(kind,**kw):
            stage=kw.get("stage")
            if kind=="connection-observation":
                measured.update(first_s=kw["observed"])
            if kind=="postponed":
                measured["deferred"]=measured.get("deferred",0)+1
            if stage=="grouping":
                measured.update(proposal=kw.get("selected"),
                         opening=kw.get("connection",{}).get("reason"),
                         forecast=kw.get("scores",{}).get("together",{}).get("gain_s"),
                         proof=bool(kw.get("proof",{}).get("ok")),
                         requested=kw.get("preferred"))
            if stage in ("pending","after-shutter"):
                unit=kw.get("incumbent",{})
                actions.append(dict(step=kw["step"],at=kw.get("at"),stage=stage,
                     seen=unit.get("visible"),group=unit.get("group"),
                     selected=kw["selected"],why=kw.get("why"),delay=kw.get("delayed"),
                     proven=bool(kw.get("proof",{}).get("ok")),fallback=kw.get("roster"),
                     posterior=kw.get("count_update"),options=kw.get("alternatives",())))
            return log(kind,**kw)
        stack.enter_context(patch.object(robot,"log",record))
        if observe:
            observe(stack,robot)
    class Start(Camera):
        simulated_opening=signal(n)
    method=arm if arm in papers else "automatic"
    def common(q):
        if q!=cfg or entry.method not in PAPERS or any(
                       entry.settings["policy"].get(k)!=v for k,v in COMMON.items()):
            raise ValueError("Different baseline or verification contract")
        return dict(entry.settings,policy=dict(entry.settings["policy"]))
    normal=RowRobot.bind
    def bind(r,camera):
        result=normal(r,camera)
        if arm in papers:
            # The recorded-program interpreter enters after the ordinary
            # first turn. Install exactly run_bound's public receiver here.
            r.ledger.strict_claims=True
            r.ledger.filter_proof=verify(cfg["instruction"],r.timing_scope)
        return result
    try:
        cam,inst=(sensor(k,m,f,proof) for k in (Start,Instrument))
        with patch.object(RowRobot,"bind",bind),patch.object(simulator,"controls",common):
            result=execute(params,m,t,method,interpreter,camera=cam,instrument=inst,
                           install=configure,extra=dict(mixed_observations=arm not in papers))
        if result["complete"] and (not proof.get("reviewed") or result["legs"][-1]!="H" or
                result["elapsed"]>720. or result["calls"]>14 or result["travel"]>240. or
                1+len(proof["observed"])!=result["calls"] or
                result.get("asked",proof["observed"])!=proof["observed"]):
            raise ValueError("Incomplete terminal")
        if entry.settings["policy"].get("connection_history") and measured.get("first_s")!=signal(n).tls:
            raise ValueError("Unverified opening signal")
    except (RuntimeError,AssertionError,IndexError,KeyError,TimeoutError,ValueError) as e:
        result=dict(complete=False,reason=str(e)[:160],error=type(e).__name__)
    result.update(proof)
    result.update(task=n,mask=m,fixture=f,phase=t,arm=arm,actual_requests=0,
                  decisions_live=actions,measurement=measured)
    return result


def run(path,resume):
    path.parent.mkdir(parents=True,exist_ok=True)
    agenda=list(jobs())
    prior=lines(path) if resume else []
    print("registered",len(agenda),"sealed",len(prior),flush=True)
    if [identity(v) for v in prior]!=agenda[:len(prior)] or len(agenda)!=len(set(agenda)):
        raise ValueError("Changed experiment")
    if len(prior)<len(agenda):
        worker=engine()
        try:
            with path.open("a" if resume else "x") as out:
                for j,job in enumerate(agenda[len(prior):],1+len(prior)):
                    r=trial(job,worker)
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
                    if not j%500:
                        print("sealed",j,flush=True)
        finally:
            worker.close()
    summary=lines(path)
    print(digest(path),Counter((v["arm"],v["complete"]) for v in summary))
    print(sum(v.get("clipped",0) for v in summary),Counter(v.get("reason") for v in summary
              if not v["complete"]).most_common(8))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    run(args.path,args.resume)
