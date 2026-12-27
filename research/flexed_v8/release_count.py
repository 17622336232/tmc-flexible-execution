"""Condition on verified primary receipts without assuming positive association.

This is a pricing model, not a predicate or a certificate. It may never
eliminate a legal continuation. One entire layout gets one observation.
"""
from dataclasses import dataclass
from itertools import product
from math import comb,fsum
from statistics import mean

from .conditional_choice import panel_parameters,estimate_rate

FAMILIES=("pooled","positive","position","total")


def validate(width,rows):
    if (not 2<=width<=8 or not rows or any(len(r)!=width or any(type(b) is not bool for b in r)
                                         for r in rows)):
        raise ValueError("Expected complete Boolean readings")


@dataclass(frozen=True)
class Forecast:
    coordinates: tuple
    counts: tuple
    marginal: float
    corr: float
    totals: tuple
    method: str

    def probability(self,prefix):
        if (len(prefix)>=len(self.coordinates) or any(type(v) is not bool for v in prefix)):
            raise ValueError("Only actual, still incomplete observations are supported")
        if self.method=="position":
            return self.coordinates[len(prefix)]
        if self.method=="pooled":
            return self.marginal
        if self.method=="positive":
            return estimate_rate(self.marginal,self.corr,len(prefix),sum(prefix))
        if self.method!="total":
            raise ValueError("Unsupported pricing rule")
        # A specific ordering among assignments of the same count has
        # probability P(K=k)/C(n,k). Sum the compatible unseen assignments.
        n=len(self.coordinates)
        m=n-len(prefix)
        y=sum(prefix)
        w=[comb(m,j)*self.totals[j+y]/comb(n,j+y) for j in range(m+1)]
        return fsum(j*p for j,p in enumerate(w))/(m*fsum(w))

    def tails(self,observed):
        """A complete conditional distribution, including all unlikely branches."""
        def visit(prefix,remaining,mass):
            if not remaining:
                yield prefix[len(observed):],mass
                return
            p=self.probability(prefix)
            if not 0.<p<1.:
                raise ValueError("Lost probability support")
            for b in (False,True):
                yield from visit(prefix+(b,),remaining-1,mass*(p if b else 1.-p))
        if any(type(v) is not bool for v in observed) or len(observed)>len(self.coordinates):
            raise ValueError("Invalid observed state")
        yield from visit(tuple(observed),len(self.coordinates)-len(observed),1.)


def one_more(model):
    """Stress the observed *distribution*, without granting a hidden layout.

    Only counts are identifiable in this exchangeable model. Each additional
    count has the weight of one scene. The smoothed prior and training data
    remain immutable. Every forecast retains support for unseen counts.
    """
    from dataclasses import replace
    if model.method!="total":
        return (model,)
    n=len(model.coordinates)
    results=[model]
    for count in range(n+1):
        counts=model.counts+(count,)
        p=sum(counts)/(n*len(counts))
        if p in (0.,1.):
            p=(sum(counts)+.5)/(n*len(counts)+1.)
        totals=tuple((counts.count(k)+comb(n,k)*p**k*(1.-p)**(n-k))/(len(counts)+1.)
                     for k in range(n+1))
        results.append(replace(model,counts=counts,marginal=p,totals=totals))
    return tuple(results)


def estimate(rows,method):
    n=len(rows[0])
    validate(n,rows)
    if method not in FAMILIES:
        raise ValueError("Unknown estimator")
    counts=tuple(map(sum,rows))
    rate,rho=panel_parameters(counts,n)
    # Same finite correction for a degenerate point estimate in both
    # usual references. No rounding of an uncertain probability to 0/1.
    if rate in (0.,1.):
        rate=(sum(counts)+.5)/(len(counts)*n+1.)
    if rho==1.:
        rho=len(counts)/(len(counts)+1.)
    marginals=tuple((sum(row)+.5)/(len(row)+1.) for row in zip(*rows))
    independent=[comb(n,k)*rate**k*(1.-rate)**(n-k) for k in range(n+1)]
    totals=tuple((counts.count(i)+p)/(len(counts)+1) for i,p in enumerate(independent))
    return Forecast(marginals,counts,rate,rho,totals,method)


def squared(prediction,row):
    validate(len(prediction.coordinates),(row,))
    return tuple((prediction.probability(row[:i])-v)**2 for i,v in enumerate(row))


def fit(clusters,minimum=5):
    """Freeze method selection before a new layout ever calls the planner."""
    if len(clusters)<minimum:
        return None,{}
    if len(set(key for key,_ in clusters))!=len(clusters):
        raise ValueError("Do not count another arm as an independent layout")
    rows=tuple(tuple(v) for k,v in clusters)
    validate(len(rows[0]),rows)
    scores={}
    for kind in FAMILIES:
        total=sum(sum(squared(estimate(rows[:i]+rows[i+1:],kind),row)) for i,row in enumerate(rows))
        scores[kind]=total/(len(rows)*len(rows[0]))
    best=min(FAMILIES,key=scores.get)
    return estimate(rows,best),scores


@dataclass(frozen=True)
class LastReading:
    schema: object
    sites: tuple
    forecast: Forecast


def condition_services(groups,rows,plan,schema,group,facts,field,model,options):
    """Transfer a pre-write prevalence forecast to *surviving* paired clocks.

    Estimate the old odds before censoring the current wait. Apply the
    likelihood ratio to each surviving observation, keeping failure mass
    unchanged within every pressure window. Never create a service time
    for a reading absent from the issued history.
    """
    from dataclasses import replace
    from .conditional_choice import support,project
    if (not isinstance(model,LastReading) or model.schema!=schema or plan.order!=model.sites
            or not isinstance(model.forecast,Forecast)
            or len(model.forecast.coordinates)!=len(plan.order)
            or len(model.forecast.counts)<5 or not options.get("require_write")
            or options.get("current_samples") is not None
            or plan.named or plan.batch or plan.collective or plan.combine_follow
            or plan.priority or plan.split_at or plan.immediate_follow
            or set(facts)!=set(plan.order[:-1]) or tuple(group)!=plan.order[-1:]
            or any(type(v) is not bool for v in facts.values()) or not any(facts.values())
            or (not plan.gated and dict(plan.filters).get("blocked") is not False)):
        return groups,{}
    prior,info=support(plan,facts,group,field,rows,0.,options)
    if not prior or info.get("censored"):
        return groups,{"count_update":"no-attempt-basis"}
    known=tuple(facts[k] for k in plan.order[:-1])
    rate=model.forecast.probability(known)
    if not 0.<rate<1.:
        return groups,{"count_update":"invalid-rate"}
    labels={}
    for item in prior["empirical"]:
        sign=project(plan,schema,group,field,item)
        if sign is not None:
            if len(sign)!=1 or type(sign[0]) is not bool:
                return groups,{"count_update":"invalid-positive"}
            labels[item.key]=sign[0]
    def share(sample):
        answered=[v for v in sample if v.key in labels]
        den=fsum(x.weight for x in answered)
        return fsum(x.weight for x in answered if labels[x.key])/den if den else None
    before=share(prior["empirical"])
    active=share(groups["empirical"])
    report=dict(method=model.forecast.method,layouts=len(model.forecast.counts),
                prior=before,conditioned=rate,before_age_adjustment=active,
                observed=sum(known),basis=info["age_from"])
    if before in (None,0.,1.) or active in (None,0.,1.):
        return groups,dict(count_update="incomplete-support",next_read=report)
    weight={k:rate/before if v else (1.-rate)/(1.-before) for k,v in labels.items()}
    streams={}
    for name,batch in groups.items():
        total=fsum(v.weight for v in batch if v.key in weight)
        updated=fsum(v.weight*weight[v.key] for v in batch if v.key in weight)
        if total<=0 or updated<=0:
            streams[name]=batch
        else:
            streams[name]=[replace(v,weight=v.weight*weight[v.key]*total/updated)
                           if v.key in weight else v for v in batch]
    report["surviving"]=share(streams["empirical"])
    return streams,dict(count_update="reweighted",next_read=report)
