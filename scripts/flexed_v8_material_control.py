"""Reproducible synthetic checks and prior-clock decision probes. No model calls."""
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

from research.flexed_v8.conditional_choice import select
from research.flexed_v8.inspection import stations
from research.flexed_v8.mobile import Costs
from research.flexed_v8.paired_choice import Plan,Window,first_batch
from research.flexed_v8.referee import read
from research.flexed_v8.schedule import (Camera,Scenario,Route,camera_proof,camera_run,
                                        itinerary,route_options)
from scripts.flexed_v8_material_protocol import CLOCK,GROUPS,PAIRS,controls,files,trial,mission_costs
from scripts.flexed_v8_diagnostics import write


def appendix():
    """Appendix B. Inputs fixed independently of the observed robot rolls."""
    def means(p,u=.04,slow_positive=None):
        x=p*.5 if slow_positive is None else slow_positive
        dist={}
        for latency,y in ((5,p-x),(10,x)):
            dist[Scenario(latency,"positive")]=y
            dist[Scenario(latency,"negative")]=.5-u/2-y
            for retry in ("negative","positive"):
                dist[Scenario(latency,"unknown",retry)]=u/4
        assert min(dist.values())>=0 and abs(sum(dist.values())-1.)<1e-10
        return {k:round(sum(w*itinerary(k,s).cost for s,w in dist.items()),6) for k in "WGP"}
    assert means(.05)==dict(W=13.72,G=9.35,P=9.885)
    assert means(.60)==dict(W=14.82,G=14.3,P=10.16)
    shifts=[]
    for x in (0.,.11):
        estimate=means(.11,slow_positive=x)
        shifts.append(round(estimate["P"]-estimate["G"],3))
    assert shifts==[-.03,.08]
    feasible=route_options(route=Route(horizon=21))
    assert [feasible[k]["admitted"] for k in "WGP"]==[True,False,True]
    common=Camera()
    comparison=[]
    for early in ((),(0,)):
        one=camera_proof(common,early,joint=False)
        joint=camera_proof(common,early)
        worst=max(camera_run(common,early,x)[0].end for x in product("NY",repeat=2))
        comparison.append(dict(early=len(early),separate=one.admitted,joint=joint.admitted,worst_s=worst))
    assert comparison[0]==dict(early=0,separate=True,joint=False,worst_s=18)
    assert comparison[1]==dict(early=1,separate=True,joint=True,worst_s=14)
    return dict(low=means(.05),high=means(.60),correlation=shifts,
                feasible21=[k for k in "WGP" if feasible[k]["admitted"]],joint=comparison)


MODES={"full":{},"no-P":dict(disable_material=True),"no-G":dict(disable_forward=True),
       "no-delay":dict(disable_defer=True),"fixed":dict(disable_experience=True),
       "wait":dict(disable_forward=True,disable_material=True),"no-second":dict(disable_second_leg=True)}


def probes():
    """Standardized input, not a saved or future model proposal.

    Compare the same mandatory visible prefix and limit at two ages.
    The empirical search role is ranked. The Boolean filter is an
    explicit proposal in this mechanism check only.
    """
    for n in GROUPS:
        cfg=trial(n)
        files(cfg)
        ctrl=controls(cfg)
        spec=ctrl["inspection"]
        a=tuple("S"+str(i) for i in range(1,5))
        b=tuple("D"+str(i) for i in range(1,5))
        # Same nominal launch pose for all controls. No new world or observation.
        goals=dict(stations(cfg["transfer"]["scene"],4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
        cost=Costs(goals,mission_costs(cfg,dict(read(cfg["history"]),two_views=read(CLOCK),series=read(PAIRS))))
        dual=getattr(spec,"pair_sources",False)
        hints=(("blocked",False),) if dual and "blocked" in spec.properties else ()
        plan=Plan(a,b,False,False,True,True,True,getattr(spec,"single_target",False),
                  hints,"sim",spec.collective,not dual)
        permitted=a+(b if dual else ("D1",) if getattr(spec,"precollect",False) else ())
        frame=Window("S1",697.,235.,13,True)
        for elapsed,choice in product((0.,4.),MODES):
            opt=dict(ctrl["policy"],**MODES[choice])
            quote=select(plan,{},False,replace(frame,seconds=frame.seconds-elapsed),spec,
                         cost,opt,elapsed,permitted)
            yield dict(group=n,elapsed=elapsed,ablation=choice,quote=quote)
        for batch in (False,True):
            quote=first_batch(replace(plan,batch=batch),replace(frame,pending=False),spec,cost,
                              ctrl["policy"],ctrl["timing_scope"])
            yield dict(group=n,elapsed=0,ablation="batch" if batch else "each",quote=quote)


def interval_checks():
    """Pair all choices with identical prices, including the paid compute fee.

    Diagnostic comparisons run without cancellation. The deployed wall
    deadline remains unchanged. Alternate evaluation order.
    """
    from scripts.flexed_v8_material_protocol import SHARED_GROUPS,history_path,OLDER
    for n in SHARED_GROUPS:
        cfg=trial(n)
        files(cfg)
        ctrl=controls(cfg)
        spec=ctrl["inspection"]
        a=tuple("S"+str(i) for i in range(1,5))
        b=tuple("D"+str(i) for i in range(1,5))
        goals=dict(stations(cfg["transfer"]["scene"],4),H=dict(x=-6.,y=-3.,z=1.2,yaw=.74))
        cost=Costs(goals,mission_costs(cfg,dict(read(cfg["history"]),two_views=read(history_path(cfg)),series=read(PAIRS))))
        dual=getattr(spec,"pair_sources",False)
        hints=(("blocked",False),) if dual and "blocked" in spec.properties else ()
        plan=Plan(a,b,False,False,True,True,True,getattr(spec,"single_target",False),
                  hints,"sim",spec.collective,not dual)
        eligible=a+(b if dual else ("D1",) if getattr(spec,"precollect",False) else ())
        for i,(lag,name) in enumerate(product((0.,1.,2.,4.),("full","no-P","no-G","no-delay","no-second"))):
            age=lag+(1.2 if history_path(cfg)==OLDER else 0.)
            frame=Window("S1",697.-age,235.,13,True)
            results=[]
            elapsed={}
            for use in ((True,False) if i%2 else (False,True)):
                opt=dict(ctrl["policy"],**MODES[name])
                opt["reuse_intervals"]=use
                row=select(plan,{},False,frame,spec,cost,opt,age,eligible,until=float("inf"))
                elapsed[use]=row.pop("compute_s")*1e3
                results.append(row)
            if results[0]!=results[1]:
                raise ValueError("Changed decision, risk or price on exact-reuse path")
            yield dict(group=n,age=age,mode=name,choice=results[0]["selected"],
                       before_ms=elapsed[False],after_ms=elapsed[True],support=results[0].get("support",0),
                       scores=results[0]["scores"],reason=results[0]["why"])


def check_table(rows):
    from statistics import median
    for n in sorted({r["group"] for r in rows}):
        arms=[r for r in rows if r["group"]==n]
        print(n,len(arms),"full choices",[(v["age"],v["choice"]) for v in arms if v["mode"]=="full"])
        for k in ("before_ms","after_ms"):
            a=[v[k] for v in arms]
            print(k,"median",round(median(a),3),"max",round(max(a),3),"over 40 ms",sum(x>.04*1000 for x in a))


def main():
    args=ArgumentParser()
    args.add_argument("--frozen",type=Path,help="Exclusive destination for all probe records")
    args.add_argument("--intervals",type=Path,help="Store a new interval reuse equivalence test")
    ns=args.parse_args()
    if ns.intervals:
        rows=list(interval_checks())
        write(ns.intervals,rows)
        check_table(rows)
        return
    checks=appendix()
    print(json.dumps(checks))
    if ns.frozen:
        rows=list(probes())
        write(ns.frozen,dict(appendix=checks,prior_clock_only=rows))
        for row in rows:
            if row["ablation"] in ("full","each","batch"):
                q=row["quote"]
                print(row["group"],row["elapsed"],row["ablation"],q["selected"],q["why"])
        print("Probes",len(rows),"over budget",sum(r["quote"]["compute_s"]>.04 for r in rows))


if __name__=="__main__":
    main()
