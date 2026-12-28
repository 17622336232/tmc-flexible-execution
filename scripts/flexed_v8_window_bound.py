"""Price the last question's released work without assuming the pending answer.

A conservative stress gives the incumbent all post-write time. Conditional
stress uses the upper opportunity frequency (not a grant) on prior handoffs.
The actual camera and release logic see none of these hypothetical facts.
"""
from statistics import median
from math import isfinite
from research.flexed_v8.experience import Price,Sample,choose,windows
from scripts import flexed_v8_receipt_compression as first


def frequency(readings,minimum,prefix,*,all_at_once,always_open,after_exposure):
    if always_open:
        return 1.,"independent"
    if all_at_once:
        return (1.,"possible-backup") if after_exposure else (0.,"barrier")
    if any(prefix):
        return 1.,"known"
    matched=[]
    distinct=set()
    for name,values in readings:
        if name in distinct or len(values)!=4 or any(type(v) is not bool for v in values):
            raise ValueError("Expected complete, distinct release observations")
        distinct.add(name)
        if tuple(values[:len(prefix)])==prefix:
            # Only the terminal local source may be acquired unconfirmed,
            # and only once its mandatory exposure actually exists.
            future=values[len(prefix):] if after_exposure else values[len(prefix):-1]
            matched.append(any(future))
    if len(matched)<minimum:
        return 1.,"sparse"
    return (1.+sum(matched))/(1.+len(matched)),"upper-one-extra"


def estimate(bank,records,legs,opt,charge,*,instrument=None):
    if instrument!=first.SIM_CERT or not (isfinite(charge) and 0<=charge<=1):
        return dict(selected="keep",why="unqualified",scores={})
    # Consent, common duties, original and alternate budget checks are
    # re-used unchanged from consider(). This estimate is an extra veto.
    q=first_score(bank,records,legs,opt,instrument=instrument)
    q.update(final_credit_weight=charge)
    if q["selected"]!="join" or not charge:
        return q
    groups={}
    for a in (.5,1.):
        post=1.+a*(q["residual_ratio"]-1.)
        pre=1.+a*(q["write_ratio"]-1.)
        samples=[]
        for name,items in bank.blocks:
            for i,(left,right) in enumerate(items):
                def clock(z):
                    return z[0]*pre+z[1]*post
                remaining=left[len(records):]
                single=sum(clock(z)-min(leg,z[1]*post) for z,leg in zip(remaining[:-1],legs))
                single+=clock(remaining[-1])
                debit=remaining[-1][1]*post*charge
                whole=clock(right)
                sample=Sample(str((a,name,i)),name,max(single,whole),(single-debit,whole,debit),
                              weight=1./len(items))
                samples.append(sample)
        slow=(len(samples)+3)//4
        draws=windows(samples,n=opt["resamples"],minimum=opt["min_rows"])
        draws["slow-joint"]=sorted(samples,key=lambda s:-s.outcome[1])[:slow]
        draws["old-slow"]=sorted(samples,key=lambda s:-max(s.outcome[0]+s.outcome[2],s.outcome[1]))[:slow]
        groups.update({str(a)+key:values for key,values in draws.items()})
    def price(mode,obs):
        sec=obs.outcome[int(mode=="join")]
        return Price(sec,sec)
    before=q["scores"]["join"]["gain_s"]
    v=choose("keep",("join",),groups,price,margin=opt["margin"],overhead=opt["compute_ms"]*.001)
    q.update(v,unadjusted=before)
    return q


first_score=first.score
base_consider=first.consider


def proposal(template,frequencies):
    from unittest.mock import patch
    def review(work,seen,bank,mode,instrument,now):
        p=work.plan
        if not p or not seen or mode!="responsive":
            return base_consider(work,seen,bank,mode,instrument,now)
        b=work.book
        def guarded(bank,records,legs,opt,*,mode,instrument):
            prefix=tuple(b.facts[s.site] for s in records)
            if (any(type(v) is not bool for v in prefix) or tuple(p.order)!=("S1","S2","S3","S4")):
                return dict(selected="keep",why="unsupported-receipts",scores={})
            w,label=frequency(frequencies.get(b.schema,()),opt["min_rows"],prefix,
                       all_at_once=p.collective,always_open=getattr(b.schema,"pair_sources",False),
                       after_exposure=getattr(b.schema,"precollect",False))
            if template=="maximum" and w>0:
                w,label=1.,"full-period"
            value=estimate(bank,records,legs,opt,w,instrument=instrument)
            return dict(value,allowance=label)
        with patch.object(first,"score",guarded):
            return base_consider(work,seen,bank,mode,instrument,now)
    return review
