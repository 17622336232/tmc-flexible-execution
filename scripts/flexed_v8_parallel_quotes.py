"""Can a quoted first-flight credit actually be used in this treatment?"""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8.conditional_choice import candidates,Calendar
from research.flexed_v8 import panel_timing as timing
from research.flexed_v8.dual_sensor import opposite
from scripts.flexed_v8_branch_trials import FIRST,price,frozen,filled,GROUPS,save,digest

LOCK="d950ec5e05a73e045f9e50913a611ae5e00314bf47982ee4a6234454c626316a"
MODES=dict(full={},forward=dict(disable_material=True),local=dict(disable_forward=True),
           stopped=dict(disable_material=True,disable_forward=True))


def arithmetic(args,limits):
    plan,frame,schema,costs,opts,scope=args
    if not timing.checks(plan,schema,opts,scope,frame):
        return dict(first="",primary=False,advance=False,photo=False,estimated_s=None),[]
    routes=[plan.route({},w,False) for w in plan.active_bits({})]
    allowed=set(plan.order)
    if not plan.collective and (not plan.gated or getattr(schema,"precollect",False)):
        allowed.update(plan.follow)
    proposals=candidates(plan,plan.order[:1],{},routes,allowed,plan.order[0],False,(),opts)
    kinds={q.mode for q in proposals}
    if "G" in kinds and opts.get("disable_forward") or "P" in kinds and opts.get("disable_material"):
        raise ValueError("Contradictory controls")
    ref=timing.assess(plan,frame,schema,costs,opts,replace(scope,parallel=False))
    gain=ref.get("scores",{}).get("together",{}).get("gain_s")
    note=dict(first=" ".join(q.label for q in proposals),primary=True,
       advance="G" in kinds,photo="P" in kinds,estimated_s=gain)
    if not limits.get("scores") or not limits.get("by_released"):
        return note,[]
    mode=timing.group_kind(plan,schema)
    series=timing.comparison_series(plan,costs.prior)
    evidence,_=timing.historical_pairs(series,mode,opts["min_rows"],uniform=True)
    clock=Calendar(plan,schema,frame,costs,opts,0.)
    legs=limits.get("front_legs")
    if legs is None:
        legs=tuple(clock.move(a,b)+clock.shot if scope.parallel and plan.advance else 0.
                   for a,b in zip(plan.order,plan.order[1:]))
    details=[]
    for block,s,b,w in evidence:
        if s["status"]!="complete":
            details.append(dict(block=block,mass=w,released=None,status=s["status"],prefix=None,
                                direct=None,written=None,sweep=None,matched=None,lower=0.,extra=0.,
                                missing=None,photo_relief=None,prefix_bound=0.))
            continue
        count=timing.releases(plan,schema,s["values"])
        extra,loss=limits["by_released"][count]
        if limits.get("backup_stress"):
            s=timing.photo_sample(s,plan,schema,opts,limits.get("backup_limits"))
        same_context=timing.direct_floor(s)
        if limits.get("direct_prefixes"):
            s=timing.direct_sample(s,plan,schema,opts,limits.get("backup_limits"))
        direct=timing.direct_floor(s)+extra-sum(b["duration"])
        stream=timing.service_span(s,legs)-sum(b["duration"])
        low=timing.difference(s,b,legs,extra,loss)[0]
        if abs(low-timing.conditional_credit(min(direct,stream),loss))>1.e-7:
            raise ValueError("Unregistered envelope")
        if plan.collective:
            prefix=len(plan.order)
        else:
            mask=[schema.matches(x) if plan.gated else (x is False) for x in s["values"]]
            prefix=next((k+1 for k,v in enumerate(mask) if v),len(plan.order))
        missing=sum(s["duration"][prefix:])
        # Only a sensitivity: discard unobserved primary clocks from the
        # direct schedule, retaining all its possible backup benefits.
        # The stationary price of matched D work remains an assumption.
        partial=timing.conditional_credit(min(same_context+extra-sum(b["duration"])-missing,stream),loss)
        details.append(dict(block=block,mass=w,released=count,status=s["status"],prefix=prefix,
                 direct=timing.conditional_credit(direct,loss),written=sum(s["write_s"]),
                 sweep=timing.conditional_credit(stream,loss),matched=sum(b["duration"]),
                 lower=low,extra=extra,missing=missing,photo_relief=sum(s["duration"])-same_context,
                 prefix_bound=partial))
    return note,details


def quotes(matched=False,legacy=False,uncapped=False):
    if digest(Path("docs/FLEXED_V8_PARALLEL_PROTOCOL.md"))!=LOCK:
        raise ValueError("Unregistered comparator")
    bank=frozen(87)[0]
    clocks=filled()[1]
    for n in GROUPS:
        for label,opt in MODES.items():
            memo={}
            def inspect(q,args):
                memo.update(quote=q,args=args)
            flags=dict(FIRST,matched_direct_prefix=matched,all_backup_time=uncapped,**opt)
            given=timing.first_resources
            if legacy:
                def given(plan,schema,scope,options):
                    return bool(scope.parallel and plan.advance),False
            with patch.object(timing,"first_resources",given):
                r=price(n,bank,clocks,flags=flags,inspect=inspect)
            q=memo["quote"]
            info,samples=arithmetic(memo["args"],q)
            def avg(k):
                return sum((v[k] or 0.)*v["mass"] for v in samples)/sum(v["mass"] for v in samples)
            metrics=dict(stream=None,immediate=None,minimum=None,fixed=None,gap=None,interruptions=None)
            if samples:
                fixed=min(avg("sweep"),avg("direct"))
                metrics.update(stream=avg("sweep"),immediate=avg("direct"),minimum=avg("lower"),
                       fixed=fixed,gap=fixed-avg("lower"),
                       interruptions=sum(v["prefix"] is not None and v["prefix"]<4 for v in samples))
            yield dict(task=n,option=label,**r,**info,**metrics,available=q.get("forward_possible"),
                 local_stress=q.get("backup_stress"),ms=1000*q["compute_s"]),[
                 dict(task=n,option=label,**x) for x in samples]


def report(prefix,**options):
    prices=[]
    sample=[]
    for row,items in quotes(**options):
        prices.append(row)
        sample+=items
        if row["option"]=="stopped":
            print(row["task"],row["first"],row["estimated_gain"],row["estimated_s"])
    for name,values in (("QUOTES",prices),("SAMPLES",sample)):
        save(prefix,name,values)
    save(prefix,"PREFIX",list(stress(prices,sample)))


def stress(prices,samples):
    from research.flexed_v8.experience import Sample,windows,layout_stress
    for row in prices:
        target=(row["task"],row["option"])
        subset=[r for r in samples if (r["task"],r["option"])==target]
        if not subset:
            continue
        def score(field):
            raw=[Sample(str(i),q["block"],0.,(q[field] or 0.,),weight=q["mass"])
                    for i,q in enumerate(subset)]
            bank=windows(raw,n=8,minimum=4)
            bank["orbit"]=layout_stress(bank)
            # This is the empirical/multiplicity part of the test.
            # It does not fabricate an ordering of service tails.
            return min(sum(v.outcome[0]*v.weight for v in s)/sum(v.weight for v in s)
                       for name,s in bank.items() if name!="slow")-.04
        yield dict(task=target[0],option=target[1],prefix=score("prefix_bound"),
                   normal=score("lower"),issued_quote=row["estimated_gain"],
                   direct=score("direct"),stream=score("sweep"),missing=max(q["missing"] or 0 for q in subset),
                   interrupted=row["interruptions"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("path",type=Path)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--matched",action="store_true")
    g.add_argument("--legacy",action="store_true")
    g.add_argument("--uncapped",action="store_true")
    opt=p.parse_args()
    report(opt.path,matched=opt.matched,legacy=opt.legacy,uncapped=opt.uncapped)
