"""A conservative *mean* overlap estimate when legacy uploads are unobserved.

This optional transfer uses successful singleton camera requests only. It
never fills in a missing timestamp, never assigns an old condition result
to another view, and cannot open a permission. Failure stress is separate.
"""
from collections import defaultdict
from math import isfinite
from statistics import mean


def setup_ceiling(rows,minimum):
    """Largest source-layout mean, conditional on a completed one-image read.

    Applicability is an explicit empirical assumption on the deployment
    mean, not a bound on individual future uploads. Group before taking the
    maximum. Do not drop slow complete singleton writes.
    """
    grouped=defaultdict(list)
    for row in rows:
        if row["n"]!=1 or row["status"]!="complete":
            continue
        delay=row.get("write_s")
        if (type(delay) not in (int,float) or not 0.<=delay<=row["duration"]
                or not isfinite(row["duration"])):
            return None
        grouped[row["block"]].append(delay)
    if len(grouped)<minimum:
        return None
    return dict(blocks=len(grouped),count=sum(map(len,grouped.values())),
                upper=max(mean(v) for v in grouped.values()))


def mean_credit(samples,leg,ceiling):
    """Bound E[min(L,T-U)] from E[min(L,T)] and an upload mean bound.

    0<=U<=T implies min(L,T-U)>=min(L,T)-U. Arbitrary association between
    total service and its own setup is allowed. Apply only to successful
    services. Sample weights must be uniform (or explicit repetitions).
    """
    if not ceiling or not samples or not isfinite(leg) or leg<0:
        return 0.
    return max(0.,mean(min(leg,duration) for duration in samples)-ceiling["upper"])
