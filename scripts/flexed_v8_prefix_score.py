"""Forward-only forecast check at actual single-reading decision points.

Each seven-layout cohort has one immutable earlier history. The return
clock and later accepted signs of the evaluated row are not predictors.
This measures the post-submission component, not accuracy or hidden state.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from math import inf
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from research.flexed_v8.prefix_history import conditional,signals
from research.flexed_v8.recent_pace import pace,changed,post_series
from scripts.flexed_v8_choice_history import (records,snapshots,assemble,sequences,ARM,instruction,save_table)
from scripts.flexed_v8_field_protocol import controls,study

TARGET=(82,83,85,86)
CHECKS=(0.,1.,3.,5.)


def estimates(data,age,plan,schema):
    live=[s for s in data if s.duration>age]
    if not live:
        return None
    weights=sum(s.weight for s in live)
    release=[s for s in live if s.status=="complete"]
    denom=sum(s.weight for s in release)
    def correct(s):
        sign=signals(s.outcome,plan,schema)
        if not sign or len(sign)!=1:
            raise ValueError("Unidentified sign")
        return sign[0]
    def quantile(q):
        remaining=weights*q
        for s in sorted(live,key=lambda r:r.duration):
            remaining-=s.weight
            if remaining<=0.:
                return s.duration-age
        return max(s.duration for s in live)-age
    return dict(median=quantile(.5),low=quantile(.1),high=quantile(.9),
           completion=denom/weights,
           release=sum(correct(s)*s.weight for s in release)/denom if denom else None)


def loss(estimate,residue,status,sign):
    return dict(mae=abs(estimate["median"]-residue),
                early=residue<estimate["low"],late=residue>estimate["high"],
                completion_error=(estimate["completion"]-int(status=="complete"))**2,
                release_error=(estimate["release"]-sign)**2 if sign is not None
                          and estimate["release"] is not None else None)


def trajectories():
    banks=dict(snapshots())
    for version,offset in (("archive",7),("before-second",0)):
        for n in TARGET:
            case=n-offset
            home,cfg,sensor=records(case)
            opts=controls(study(n))["policy"]
            pair=getattr(sensor,"pair_sources",False)
            plan=SimpleNamespace(gated=not pair,order=("S1","S2","S3","S4"),filters=(("blocked",False),))
            frozen=banks[version]["series"]
            pool=post_series(frozen,sensor)
            question={instruction(sensor):sensor.name("S1")}
            row=assemble([sequences(home,m,question) for m in ARM],"held")
            for j,t in enumerate(row["each"]):
                visible={}
                past=[]
                for i,c in enumerate(t["observations"][:3]):
                    setup=t["write_s"][i]
                    if c["scope"]!="instrument" or setup is None:
                        raise ValueError("No comparable clock before write")
                    # Construct both forecasts before accessing this answer.
                    queries=[]
                    scale=pace(pool,past,opts["min_rows"])
                    moved=changed(pool,scale,cfg["per_request"]-setup)
                    for age in CHECKS:
                        groups,diagnostic=conditional(plan,visible,sensor,frozen,age,opts,inf,written=True)
                        alternate=estimates(groups["empirical"],age,plan,sensor) if groups else None
                        adjusted=estimates(moved,age,plan,sensor)
                        if len({s.block for s in moved if s.duration>age and s.status=="complete"})<opts["min_rows"]:
                            adjusted=None
                        queries.append((age,estimates(pool,age,plan,sensor),alternate,diagnostic,adjusted))
                    duration=t["duration"][i]-setup
                    status=c["status"]
                    sign=signals(c["outcome"],plan,sensor)[0] if status=="complete" else None
                    for age,base,test,d,adjusted in queries:
                        if duration<=age:
                            continue
                        outcome=lambda z:loss(z,duration-age,status,sign) if z else None
                        yield dict(group=case,series=j,rank=i+1,age=age,current=status,why=d["status"],
                                   base=outcome(base),matched=outcome(test),recent=outcome(adjusted))
                    if sign is None:
                        break
                    visible[plan.order[i]]=sign
                    past.append(duration)


def summarize(data,alternative="matched"):
    for stage in ("first","second","both"):
        for age in CHECKS:
            subset=[s for s in data if s["age"]==age and (stage=="both" or (s["group"]<81)==(stage=="first"))]
            copies=[s for s in subset if s[alternative] and s["base"]]
            for k in ("base",alternative):
                def avg(metric):
                    per_layout=defaultdict(list)
                    for s in copies:
                        value=s[k][metric]
                        if value is not None:
                            per_layout[s["group"]].append(value)
                    return round(mean(mean(v) for v in per_layout.values()),6) if per_layout else ""
                yield dict(stage=stage,elapsed_s=age,method=k,issued_and_alive=len(subset),
                    not_completed=sum(s["current"]!="complete" for s in subset),
                    no_base=sum(s["base"] is None for s in subset),no_alternative=sum(s[alternative] is None for s in subset),
                    supported=len(copies),supported_layouts=len({s["group"] for s in copies}),
                    supported_unresolved=sum(s["current"]!="complete" for s in copies),
                    residual_mae_s=avg("mae"),below_p10=avg("early"),above_p90=avg("late"),
                    completion_brier=avg("completion_error"),release_brier=avg("release_error"),
                    breakdown=" ".join(k+"="+str(v) for k,v in sorted(Counter(s["why"] for s in subset).items()))
                                if alternative=="matched" else "")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("table",type=Path)
    a=p.parse_args()
    data=list(trajectories())
    summary=[dict(comparison=label,**v) for label in ("matched","recent") for v in summarize(data,label)]
    save_table(a.table,summary)
    for v in summary:
        if v["stage"]=="both":
            print(v)
