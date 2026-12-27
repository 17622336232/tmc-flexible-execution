"""Independent exhaustive cost evaluator for the same second-request actions.

Shared controller, movement permissions, forecasts, service budget and
proof obligations. Enumerate pending outcomes, replay each available
body program in arrival order and minimize worst mean time difference.
"""
from itertools import product
from time import perf_counter


def elapsed(clock,pose,ready,remaining,first,width):
    t=0.
    photo=False
    def travel(site):
        nonlocal pose,t,photo
        if pose!=site:
            t+=clock.legs[pose,site]
            pose=site
            photo=False
    def expose():
        nonlocal t,photo
        if not photo:
            t+=clock.photos[pose]
            photo=True
    def wait(stop,seconds,submission):
        nonlocal t
        end=t+seconds
        if stop and (pose,stop) in clock.stops and submission+clock.fee<seconds:
            t+=submission+clock.fee
            travel(stop)
            if t<end:
                expose()
        t=max(t,end)
    wait(first,remaining,0.)
    ordered=((first,) if first in ready else ())+tuple(v for v in ready if v!=first)
    while ordered:
        consumed,ordered=ordered[:width],ordered[width:]
        for k in consumed:
            travel(k)
            expose()
        time=clock.readable(consumed)
        wait(ordered[0] if ordered else "",time.seconds,time.write)
    travel("H")
    if t>720.:
        raise ValueError("Over horizon")
    return t


def enumerate_actions(panel,plan,known,group,targets,age,here,until,*,costs=None):
    if not panel.history or set(plan.head)-set(known) or plan.collective:
        return {},{}
    seen=tuple(known[x] for x in plan.head)
    scores=[]
    if costs is None:
        costs={}
    for index_clock,clock in enumerate(panel.history):
        times=dict.fromkeys(targets,0.)
        try:
            request=clock.readable(group)
            left=request.seconds-request.write-age
            if left<=0:
                continue
            for values in product((False,True),repeat=len(plan.tail)):
                if perf_counter()>=until:
                    return {},{"veto":"calculation-limit"}
                weight=1.
                for index,k in enumerate(values):
                    prob=panel.forecast.probability(seen+values[:index])
                    weight*=prob if k else 1.-prob
                bits=dict(zip(plan.order,seen+values))
                due=[d for d in plan.follow if d not in known and d not in group and bits["S"+d[1:]]]
                for name,first in targets.items():
                    key=index_clock,values,name
                    if key not in costs:
                        costs[key]=elapsed(clock,here,due,left,first,plan.width)
                    times[name]+=weight*costs[key]
        except (KeyError,ValueError):
            return {},{}
        scores.append({key:min(times["W"]-t,(1.-panel.loss)*(times["W"]-t)) for key,t in times.items()})
    if not scores:
        return {},{}
    low={key:min(s[key] for s in scores) for key in targets}
    return low,dict(eligible=len(scores),next_probability=panel.forecast.probability(seen),low=low)
