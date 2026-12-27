"""Upper credit for a stronger individual-reading reference (V8, IV-V).

Nothing here dispatches an action. A conditional program has to be fixed
before a sample clock is applied. The unknown primary bit is absent from
the key, from the destination decision and from the continuation penalty.
"""
from dataclasses import dataclass,replace
from itertools import product
from math import isfinite
from time import perf_counter

from .conditional_choice import Prefix,reserve
from .dual_sensor import opposite
from .paired_choice import steps


@dataclass(frozen=True)
class FixedVisit:
    destination: str
    body: float
    extra: float
    paths: int

    def advantage(self,service,write):
        if not 0<=write<service or not isfinite(service):
            raise ValueError("Unknown in-flight cost")
        return max(0.,min(self.body,service-write)-self.extra)


def confirmed(p,seen):
    """Require an identical first released job in EVERY completion."""
    if (p.collective or p.named or p.batch or p.priority or p.immediate_follow or
          p.combine_follow or p.split_at or not p.delay or not p.advance or not p.finish or
          set(seen)!=set(p.order[:-1]) or any(type(v) is not bool for v in seen.values())):
        return None
    paths=[p.route(seen,w,True) for w in p.active_bits(seen)]
    if (not paths or any(len(a)<2 or a[0]!=p.order[-1:] or len(a[1])!=1 for a in paths)):
        return None
    k=paths[0][1][0]
    if k not in p.follow or not seen.get(opposite(k)) or any(a[1]!=(k,) for a in paths):
        return None
    return k


def future(frame,order,goals,opt):
    """All previous visits and services cost their full reservation bounds."""
    legs=sum(steps(goals,a,b) for a,b in zip(order,order[1:]))
    prior=len(order)-1
    motion=legs*opt["move_bound"]
    spent=motion+prior*(opt["service_bound"]+opt["photo_bound"])+(
               legs+3*prior+1)*opt["check_bound"]+len(order)*opt["compute_ms"]*.001
    return replace(frame,at=order[-1],seconds=frame.seconds-spent,motion=frame.motion-motion,
                   sends=frame.sends-prior,pending=True)


def programs(plan,sweep,work,calendar,scope,until):
    """Index a predeclared stronger comparator by the visible prefix alone.

    Compare the original deferred order and the proposed order. A trial
    cannot use a quicker return from another branch. If the price of
    staying in the original order depends on the pending answer, charge
    the largest possible additional motion. No credit for a handback.
    """
    from .panel_timing import movement
    opt=calendar.options
    if (not scope.parallel or not scope.defer or opt.get("disable_forward") or
            opt.get("disable_defer") or plan.named or plan.collective or not plan.delay or
            not plan.advance or not opt.get("require_write") or work.pending or
            len(plan.order)!=4 or work.at!=plan.order[0] or
            sweep.order!=plan.order or sweep.follow!=plan.follow and not plan.follow_open):
        return {},dict(status="not-eligible",confirmed=0,covered=0)
    endpoint=future(work,plan.order,calendar.costs.goals,opt)
    edges={}
    offered=0
    result={}
    for prefix in product((False,True),repeat=len(plan.order)-1):
        if perf_counter()>=until:
            raise TimeoutError("No time for last launch assessment")
        seen=dict(zip(plan.order,prefix))
        for p in ([sweep] if sweep.follow==plan.follow else [sweep,plan]):
            dest=confirmed(p,seen)
            if not dest:
                continue
            offered+=1
            worlds=list(p.active_bits(seen))
            paths={p.route(seen,w,True) for w in worlds}
            act=Prefix("G",(dest,),True)
            proof=reserve(paths,endpoint,calendar.costs.goals,opt,act,until=until,legs=edges)
            if not proof["ok"]:
                if proof["reason"]=="calculation-limit":
                    raise TimeoutError("No time to check pending action")
                continue
            increments=[]
            for w in worlds:
                a=p.route(seen,w,True)
                b=sweep.route(seen,w,True)
                if sorted(a)!=sorted(b):
                    raise ValueError("Mismatched remainder")
                increments.append(movement(calendar,a)-movement(calendar,b))
            delay=max(0.,max(increments))
            body=calendar.move(p.order[-1],dest)+calendar.shot
            if not (isfinite(body) and body>0 and isfinite(delay)):
                raise ValueError("No finite service estimate")
            # A reversed order places the unresolved local detail first,
            # so there cannot be two different fixed successors.
            if prefix in result:
                raise ValueError("Ambiguous last-leg policy")
            result[prefix]=FixedVisit(dest,body,delay,len(paths))
    return result,dict(status="checked",confirmed=offered,covered=len(result))


def priced(sample,rule,plan,schema,opt):
    from .panel_timing import typed,valid_shape
    if not rule or not typed(sample) or not valid_shape(sample,len(plan.order),opt["service_bound"]):
        return sample
    xs=sample["values"][:-1]
    if plan.gated:
        if not all(schema.valid(schema.first,x) for x in xs):
            raise ValueError("Unknown primary type")
        prefix=tuple(schema.matches(x) for x in xs)
    else:
        flag=dict(plan.filters).get("blocked")
        if type(flag) is not bool or any(type(x) is not bool for x in xs):
            raise ValueError("No typed condition")
        prefix=tuple(x is flag for x in xs)
    if prefix not in rule:
        return sample
    s=rule[prefix]
    return dict(sample,last_forward_s=s.advantage(sample["duration"][-1],sample["write_s"][-1]))
