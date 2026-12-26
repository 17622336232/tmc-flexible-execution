"""Exact local reductions of a single comparison in V8 Eq. 5 and 6.

Never pool evidence or permissions. Each branch is certified before
calling this module. The cost/risk envelope is rebuilt at every decision.
"""


def dominated(terms,horizon,largest_time,slack):
    """Omit dominated arithmetic *only* far from deadlines.

    For matching start, arrival, debit, success weight and released debit,
    uncapped loss is zero and the same monotone transform is applied to
    T_left - T_right. The smaller tail difference is worse, regardless
    of the remaining service. Preserve near ties with different summands
    so the reduction cannot flip a decision at the numeric threshold.
    """
    if len(terms)<2:
        return terms
    best={}
    for v in terms:
        start,left,stop,right,cost,weight,released=v
        if max(start,stop,largest_time)+max(left,right)+slack>=horizon-1e-7:
            return terms
        key=(start,stop,cost,weight,released)
        gap=left-right
        if key not in best or gap<best[key]:
            best[key]=gap
    return tuple(v for v in terms if v[1]-v[3]<=best[(v[0],v[2],v[4],v[5],v[6])]+1e-7)


def weighted(groups,values):
    """Same samples in the same summation order, one pass per resample."""
    gains={}
    risks={}
    for name,samples in groups.items():
        total=benefit=risk=0.
        for row in samples:
            gain,loss=values[row.key]
            weight=row.weight
            total+=weight
            benefit+=weight*gain
            risk+=weight*loss
        gains[name]=benefit/total
        risks[name]=risk/total
    return gains,risks
