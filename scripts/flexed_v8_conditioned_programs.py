"""Compare existing programs on the same released conditions and motion.

No counterfactual original GPT calls. TypeFly and SRDrone use the actual
previous first program with original interpreter and streaming prefix.
Always label the artificial offer. Only the evaluator sees the timing
optimum of the two extrema sweeps and outcomes of today's later reads.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from statistics import mean

from scripts.flexed_v8_calibrated_follow import (verified,independent,key,overlaid,archive,weight,
        observations,PREVIOUS,GROUPS,SOURCES,masks,save_table,snapshots)
from scripts.flexed_v8_width_control import (engine,Calendar,paper,replay,entry,prior,
        mission_costs,calibrate,study,controls,read,BANK,PHASES)
from scripts.flexed_v8_choice_gate import DEPLOY,artificial
from scripts.flexed_v8_row_envelope import barrier,SITES,fixed
from scripts.flexed_v8_calendar_control import optimistic

PROGRAMS=("srdrone","typefly","frozen","refreshed","assigned")
EXTREMA=(81,87)


def targets(groups):
    hist={k:weight(groups,g) for k,g in (("prior",PREVIOUS),("joint-01",SOURCES),("field-02",GROUPS))}
    union={n:sorted({m for part in hist.values() for m in part[n]}) for n in GROUPS}
    for n in EXTREMA:
        union[n]=["".join(str(int(b)) for b in v) for v in masks(n-7)]
    return hist,union


def controls_grid(platform,union):
    previous=read(BANK)
    updated=dict(snapshots())["before-second"]
    proposed,_=artificial()
    tools=engine()
    try:
        for n in GROUPS:
            cfg=study(n)
            scene=cfg["transfer"]["scene"]
            plans={m:entry(n,m,protocol=study) for m in ("srdrone","typefly","flexed")}
            h=prior(n-7,previous)
            latest=prior(n-7,updated)
            flight=calibrate(cfg,mission_costs(cfg,h),None)
            for mask,p in product(union[n],PHASES):
                bits=tuple(k=="1" for k in mask)
                for name in PROGRAMS:
                    cal=Calendar(platform,scene)
                    if name in ("srdrone","typefly"):
                        result=paper(n,name,bits,p,plans[name],tools,flight,None,protocol=study,
                                     rules=controls,install=cal.install)
                        if name=="typefly" and result["complete"]:
                            result.update(ideal_prefix_s=optimistic(plans[name][0],result))
                            if abs(result["overlap"]-plans[name][1])>1.e-5:
                                raise ValueError("Extra overlapping service on the streaming reference")
                    else:
                        offer=proposed[n] if name=="assigned" else plans["flexed"]
                        hist=h if name=="frozen" else latest
                        updates=None if name=="frozen" else DEPLOY
                        result=replay(n,bits,p,"frozen-flexed",offer,hist,cal,experiment=updates)
                    yield dict(group=n,mask=mask,phase=p,arm=name,legs=cal.legs,
                            missing=cal.stats["fallbacks"],thin=cal.stats["sparse"],**result)
            print("verified",n,len(union[n]),flush=True)
    finally:
        tools.close()


def checked(data,universe):
    book={(r["group"],r["mask"],r["phase"],r["arm"]):r for r in data}
    required={(n,mask,p,a) for n in GROUPS for mask,p,a in product(universe[n],PHASES,PROGRAMS)}
    if (len(book)!=len(data) or set(book)!=required or
            any(not r["complete"] or r["calls"]>14 or r["elapsed"]>720 or r["travel"]>240 for r in data)):
        raise ValueError("An unseen replan, incomplete controller or missing record blocks this comparison")
    return book


def envelope(book,clocks):
    """No reference time is substituted for an unexecuted intervention."""
    for n in EXTREMA:
        for seq,p in product(masks(n-7),PHASES):
            m="".join(str(int(b)) for b in seq)
            bound=barrier(clocks,p,seq)
            required={"D%d"%(i+1) for i,b in enumerate(seq) if b}
            for arm in PROGRAMS:
                v=book[n,m,p,arm]
                legs=v["legs"]
                visits=[x[-1] for x in legs]
                eligible=bool(tuple(visits[:4])==SITES and visits[-1]=="H" and
                     len(visits)==len(required)+5 and set(visits[4:-1])==required and
                     v["shots"]==5+len(required) and not v["missing"])
                # The first streamed move starts *before* the 6s planning
                # response. It gets this same credit in its own bound.
                lead=v["overlap"] if arm=="typefly" else 0.
                if not 0<=lead<=min(6.,clocks["warehouse","move","H","S1"]["median_s"]):
                    raise ValueError("Unsupported prefix timing")
                actual_bound=dict(bound,ideal_s=bound["ideal_s"]-lead,
                                  unchanged_route_s=bound["unchanged_route_s"]-lead)
                slack=v["elapsed"]-actual_bound["ideal_s"] if eligible else None
                if slack is not None and slack<-.0001:
                    raise ValueError("Program beat a compatible bound. Check action grammar.")
                yield dict(group=n,phase=p,arm=arm,details=len(required),mask=m,
                    matched=eligible,raw=v["elapsed"],slack=slack,entry_lead=lead,**actual_bound)


def reduce_bounds(rows):
    for n,arm in product(EXTREMA,PROGRAMS):
        for bucket in ("one","many","all"):
            seq=[r for r in rows if r["group"]==n and r["arm"]==arm and
                 (bucket=="all" or (r["details"]==1)==(bucket=="one"))]
            ok=[v for v in seq if v["matched"]]
            def avg(k):
                return round(mean(v[k] for v in ok),6) if ok else ""
            yield dict(group=n,arm=arm,scope=bucket,total=len(seq),matched=len(ok),
                    mean_s=avg("raw"),ideal_s=avg("ideal_s"),remaining_s=avg("slack"),
                    primary_four_regret_s=avg("first_group_loss_s"),
                    primary_each_regret_s=avg("first_single_loss_s"),
                    intermediate_only_s=avg("hybrid_only_s"),tail_order_s=avg("post_release_s"),
                    near_optimal=sum(abs(r["slack"])<.001 for r in ok),
                    entry_lead_s=avg("entry_lead"),thin=sum(v["support"]<4 for v in ok))


def compare(book,hist):
    """Each task family gets one vote regardless of observed count or number of arms."""
    for label,mix in hist.items():
        for n in (*GROUPS,"all"):
            tasks=GROUPS if n=="all" else (n,)
            def statistic(fn,arm):
                return round(mean(mean(fn(book[k,m,p,arm],book[k,m,p,"srdrone"],book[k,m,p,"typefly"])
                          for m,p in product(mix[k],PHASES)) for k in tasks),6)
            cost=lambda x:x["elapsed"]+.001*x.get("cpu_ms",0.)
            for a in PROGRAMS:
                avg=lambda f:statistic(f,a)
                yield dict(source=label,task=n,arm=a,layouts=sum(len(mix[k]) for k in tasks),
                      seconds=avg(lambda r,s,t:cost(r)),wait_s=avg(lambda r,s,t:r["wait"]),
                      calls=avg(lambda r,s,t:r["calls"]),travel_s=avg(lambda r,s,t:r["travel"]),
                      cpu_ms=avg(lambda r,s,t:r.get("cpu_ms",0.)),
                      overrun=avg(lambda r,s,t:r.get("expired",0)>0),
                      gain_vs_tree_s=avg(lambda r,s,t:cost(s)-cost(r)),
                      gain_vs_script_s=avg(lambda r,s,t:cost(t)-cost(r)),
                      ideal_typefly_gap_s=avg(lambda r,s,t:t["ideal_prefix_s"]-cost(r)),
                      faster_both=avg(lambda r,s,t:cost(r)+.0001<min(cost(s),cost(t))),
                      thin=avg(lambda r,s,t:bool(r["thin"])),fallback=avg(lambda r,s,t:bool(r["missing"])))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("tape",type=Path)
    p.add_argument("prefix",type=Path)
    p.add_argument("--read",action="store_true")
    p.add_argument("--connectors",action="store_true",
                   help="use the precommitted union of thin directions for every program")
    args=p.parse_args()
    timing=overlaid(list(archive()),list(independent(verified())),"backfill")
    if args.connectors:
        from scripts.flexed_v8_connector_clocks import panel,required
        extra=panel()
        timing=overlaid(timing,extra,"backfill")
    observed,indices=targets(list(observations()))
    if not args.read:
        with args.tape.open("x",encoding="utf-8") as stream:
            for r in controls_grid(timing,indices):
                if args.connectors:
                    r["connector_clocks"]=True
                print(json.dumps(r,allow_nan=False),file=stream)
    book=checked([json.loads(l) for l in args.tape.read_text().splitlines()],indices)
    if any(r.get("connector_clocks",False)!=args.connectors for r in book.values()):
        raise ValueError("A tape cannot be re-labelled as using different clocks")
    if args.connectors:
        save_table(Path(str(args.prefix)+"_CONNECTORS.csv"),extra)
        gap=required(book.values(),timing)
        if gap or any(v["missing"] or v["thin"] for v in book.values()):
            raise ValueError("Incomplete support on at least one retained trace: %r"%gap)
    bounds=list(envelope(book,{key(v):v for v in timing}))
    programs=list(compare(book,observed))
    save_table(Path(str(args.prefix)+"_ENVELOPE.csv"),list(reduce_bounds(bounds)))
    save_table(Path(str(args.prefix)+"_PROGRAMS.csv"),programs)
    save_table(Path(str(args.prefix)+"_FIXED.csv"),
               [r for q in ("median_s","high_s") for r in fixed({key(v):v for v in timing},q)])
    for r in programs:
        if r["task"]=="all":
            print(*(r[k] for k in ("source","arm","seconds","gain_vs_tree_s","gain_vs_script_s","fallback")))
