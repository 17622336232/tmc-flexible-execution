"""Versioned V8 decision hook with a veto for unsupported recovery risks."""
from collections import Counter
from math import fsum
from time import perf_counter
from research.flexed_v8 import panel_timing as pt
from scripts import flexed_v8_prefix_cost as prior
from scripts.flexed_v8_prefix_evidence import key
from scripts.flexed_v8_mission_price import reset


def counterpart(row,x,cut,plan,schema,opt):
    """Classify missing receipts by complete historical service, never by future truth."""
    if not cut or not cut.full:
        return "changed-prefix"
    possible=[g for g in row["together"] if pt.typed(g)]
    if not possible:
        return "no-same-layout-group"
    if row["disagreement"] or any(not pt.valid_shape(y,1,opt["service_bound"]) for y in possible):
        return "failed-or-conflicting-group"
    first=possible[0]["values"]
    if any(tuple(y["values"])!=tuple(first) for y in possible):
        return "failed-or-conflicting-group"
    if pt.releases(plan,schema,first):
        return "nonempty-tail"
    try:
        prior.witness(plan,schema,row,x,cut,opt)
    except ValueError:
        return "unmatched-observation"
    return "measured-empty-tail"


def risk(history,field,plan,schema,opt,cuts):
    """One additional uncertainty scenario cannot rescue a failed candidate.

    A row with no same-layout group has no positive support. Even when
    supported, clocks from a nonempty continuation cannot stand in for an
    interrupted no-tail case without an adverse scenario.
    """
    mass=[]
    counts=Counter()
    group_mass=[]
    for row in history:
        if row["field"]!=field:
            continue
        group=[v for v in row["together"] if pt.typed(v)]
        if group:
            group_mass.append(sum(not pt.valid_shape(y,1,opt["service_bound"])
                      or bool(pt.releases(plan,schema,y["values"])) for y in group)/len(group))
        holds=[x for x in row["each"] if pt.typed(x)]
        if holds:
            rejected=empty=0
            for x in holds:
                if x["status"]=="complete":
                    continue
                cut=cuts.get(key(field,row["block"],x))
                if x["status"]=="timeout" and cut and cut.full:
                    # Existing signed model already bounds a matching outage.
                    # It can neither provide new support nor be silently erased.
                    counts["retained-timeout"]+=1
                    continue
                flag=counterpart(row,x,cut,plan,schema,opt)
                counts[flag]+=1
                if flag=="measured-empty-tail":
                    empty+=1
                else:
                    rejected+=1
            mass.append((rejected/len(holds),empty/len(holds)))
    alt=fsum(group_mass)/len(group_mass) if group_mass else 1.
    own=fsum(a for a,b in mass)/len(mass) if mass else 1.
    cross=fsum(b for a,b in mass)*alt/len(mass) if mass else 0.
    return dict(unidentified=own,opposite_tail=cross,upper=own+cross,flags=dict(counts))


def decide(plan,frame,schema,costs,options,scope,*,delayed=False,strict=True,cuts=None):
    """Use the signed deployment's normal guard plus adverse receipt uncertainty.

    An adverse mass has lower risk zero for the reference, upper risk one
    for the unknown alternative. Its own pressure scenario gives the two
    programs equal exposure elsewhere, so positive mass vetoes the change.
    """
    start=perf_counter()
    ceiling=options["compute_ms"]*.001
    if not cuts:
        return prior.programs.previous(plan,frame,schema,costs,options,scope,delayed=delayed)
    q=prior.decide(plan,frame,schema,costs,options,scope,delayed=delayed,strict=strict,cuts=cuts)
    # Nothing in this guard changes a delegated batch, a user-imposed
    # order, or a single-target stop. Never create new positive support.
    if (q.get("estimator")!="fixed-continuations" or plan.batch or plan.named
         or q.get("preferred")!="each"):
        return q
    try:
        data=pt.comparison_series(plan,costs.prior)
        limits=risk(data,pt.group_kind(plan,schema),plan,schema,options,cuts)
    except (KeyError,ValueError):
        limits=dict(upper=1.,flags={"missing-contract":1})
    q=dict(q,receipt_risk=limits)
    if limits["upper"]>0 and q.get("changed"):
        q=reset(q,"unidentified-receipt-risk")
        q.update(alternative="unsupported",pre_veto=q.pop("scores",{}))
    if perf_counter()-start>=ceiling:
        q=reset(q,"calculation-limit")
    return dict(q,compute_s=perf_counter()-start)
