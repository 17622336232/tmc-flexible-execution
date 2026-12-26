"""Pre-mission calibration for one target in a public, unique roster.

Only predict the response distribution. No imagined ID, fact, report, site
prior, completion credit, new action or identity release is created here.
"""
from collections import defaultdict
from dataclasses import replace
from statistics import mean


def reader_id(schema):
    from .mobile_baselines import read_instruction
    from hashlib import sha256
    return sha256(read_instruction(schema).encode()).hexdigest()


def calibrated(old,schema,bank):
    """Replace all mixed survey/search priors for the supported role."""
    if not getattr(schema,"single_target",False) or not getattr(schema,"pair_sources",False):
        return old
    key=reader_id(schema)
    if (key!=bank["reader"] or any(v.get("reader")!=key or v["n"]!=1 for v in bank["events"])):
        raise ValueError("Mismatched single-target sensor")
    # No inherited ordinal timings after a format mismatch. The paired
    # channels use only their own front and complementary camera roles.
    return dict(old,two_views=list(bank["events"]),series=[],stage_series=[],observed_shapes=[])


def brier(samples,remaining,minimum):
    """Leave a whole layout out, grouping duplicate inspections in one vote."""
    by=defaultdict(list)
    for s in samples:
        if s.status!="complete" or len(s.outcome)!=1 or type(s.outcome[0]) is not bool:
            return None
        by[s.block].append(int(s.outcome[0]))
    if len(by)<max(minimum,2) or remaining<=1:
        return None
    observed={k:mean(v) for k,v in by.items()}
    p=mean(observed.values())
    if not 0<p<1:
        return None
    def error(f):
        return mean(mean((f(k)-z)**2 for z in by[k]) for k in by)
    reference=error(lambda key:(sum(observed.values())-observed[key])/(len(by)-1))
    candidate=error(lambda key:1./remaining)
    return dict(empirical=p,finite=1./remaining,loo=reference,loo_finite=candidate,layouts=len(by))


def estimate(groups,plan,schema,field,group,facts,age,history,options,prior):
    """Change the prior hazard only if labelled historical prediction improves.

    Keep the observed distribution of post-upload time *conditional on
    each sign*, update by survival at this age, and bootstrap by layout.
    Never discard risk controls because a stratum is absent or inconvenient.
    """
    if (not options.get("finite_search") or not groups or not plan.named or plan.batch
            or not getattr(schema,"single_target",False) or len(group)!=1
            or field!="identity_match" or not options.get("balance_layouts")
            or not all(k.startswith("S") for k in plan.order)
            or not getattr(schema,"registry",None) or schema.target not in schema.registry
            or len(plan.order)!=len(schema.registry) or len(set(schema.registry))!=len(plan.order)
            or not set(facts).issubset(plan.order) or any(v is not False for v in facts.values())):
        return groups,{}
    rank=len(facts)+1
    key=reader_id(schema)
    if any(v.get("reader")!=key for v in history if v["field"]==field):
        return groups,dict(search_prior="mixed-shapes")
    # A failed pre-upload attempt cannot be the in-flight observation.
    # Any other unusable history leaves the original policy unchanged.
    from .conditional_choice import support
    if any(v.get("status")!="complete" and not (
                 v.get("write_s") is None and prior["age_from"]=="local-write" and v.get("status")=="timeout")
           for v in history if v["field"]==field and v["n"]==1 and v.get("rank")==rank):
        return groups,dict(search_prior="failed-history")
    zero=groups if age==0. else support(plan,facts,group,field,history,0.,options)[0]
    if not zero:
        return groups,{}
    samples=zero["empirical"]
    proof=brier(samples,len(plan.order)-len(facts),options["min_rows"])
    if proof is None or proof["loo_finite"]>=proof["loo"]:
        return groups,dict(search_prior="rank",calibration=proof)
    # Keep the whole empirical interval for duration. Conditional positive
    # and negative distributions must both be visible before applying any
    # prior to a later clock. Sparse terminal stages use ordinary support.
    active=groups["empirical"]
    split=lambda rows,sign:[s for s in rows if s.outcome==(sign,)]
    bins={(k,f):split(rows,f) for k,rows in (("base",samples),("live",active)) for f in (False,True)}
    if any(len({v.block for v in seq})<2 for seq in bins.values()):
        return groups,dict(search_prior="unidentified-tail")
    def mass(seq):
        return sum(x.weight for x in seq)
    positive=proof["finite"]*mass(bins["live",True])/mass(bins["base",True])
    negative=(1-proof["finite"])*mass(bins["live",False])/mass(bins["base",False])
    q=positive/(positive+negative)
    proof.update(conditioned=q,remaining=len(plan.order)-len(facts))
    # Apply a single pre-survival likelihood ratio to the *actual* members
    # of each group, including the slow tail. Do not reinsert a layout
    # the bootstrap did not draw, or pin every scenario to the same rate.
    p=proof["empirical"]
    if abs(p-proof["finite"])<1.e-12:
        return groups,dict(search_prior="unchanged",calibration=proof)
    ratios={True:proof["finite"]/p,False:(1.-proof["finite"])/(1.-p)}
    adjusted={k:[replace(s,weight=s.weight*ratios[s.outcome[0]]) for s in rows]
              for k,rows in groups.items()}
    return adjusted,dict(search_prior="validated-roster",calibration=proof)
