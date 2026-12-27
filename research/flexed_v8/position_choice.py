"""Price a stop without a shutter before the destination is known.

The only branch data here are historical *returned* readings. All worlds,
even those absent in the sample, must satisfy the resource check in
position_move before a departure. No images, simulator grades or future
flight records are available to this module.
"""
from collections import defaultdict
from dataclasses import dataclass,replace
from itertools import permutations
from math import isfinite
from statistics import median
from time import perf_counter

from .conditional_choice import project,role,support
from .dual_sensor import opposite
from .experience import Price,choose


@dataclass(frozen=True)
class Timing:
    seconds: float
    high: float
    layouts: int
    direct: bool


def geometry(goals):
    """Match the declared observation points, not an episode or image ID."""
    return tuple((k,tuple(round(p[c],3) for c in ("x","y","z","yaw")))
                 for k,p in sorted(goals.items()))


@dataclass(frozen=True)
class Panel:
    geometry: tuple
    legs: tuple

    @classmethod
    def bind(cls,goals,rows):
        items={}
        for r in rows:
            if r["kind"]!="move":
                continue
            a,b=r["source"],r["target"]
            if a not in goals or b not in goals or a==b or (a,b) in items:
                raise ValueError("Unbound or duplicate clock direction")
            if (not 0<r["median_s"]<=r["high_s"] or not isfinite(r["high_s"]) or
                    not 0<=r["indirect"]<=r["trips"] or not 1<=r["layouts"]<=r["trips"]):
                raise ValueError("Invalid physical calibration")
            items[a,b]=Timing(r["median_s"],r["high_s"],r["layouts"],not r["indirect"])
        return cls(geometry(goals),tuple(items.items()))

    def available(self,goals,minimum):
        if self.geometry!=geometry(goals):
            return {}
        return {k:t for k,t in self.legs if t.layouts>=minimum}

    def coverage(self):
        """Discard simulated durations before the controller is initialized."""
        return Coverage(self.geometry,tuple((a,b,r.layouts,r.direct) for (a,b),r in self.legs))


@dataclass(frozen=True)
class Coverage:
    geometry: tuple
    directions: tuple

    def forecast(self,costs,minimum):
        """Use the original online estimator and historical role residuals.

        Coverage counts only decide whether later motion can be verified.
        The observed price of the held-out leg is not a scheduling input.
        """
        if self.geometry!=geometry(costs.goals):
            return {}
        result={}
        spans=defaultdict(lambda:defaultdict(list))
        for v in costs.prior.get("role_legs",()):
            if 0.<v["seconds"] and isfinite(v["seconds"]) and isfinite(v["meters"]):
                spans[v["roles"]][v["block"]].append(v["seconds"]-v["meters"])
        excess={}
        for role,groups in spans.items():
            if len(groups)>=minimum:
                values=sorted(median(v) for v in groups.values())
                excess[role]=max(0.,values[(9*len(values)-1)//10]-median(values))
        for a,b,observed,direct in self.directions:
            role=a[0]+b[0]
            if observed<minimum or role not in excess:
                continue
            value=costs.front_duration(a,b,minimum)
            t=value[0] if isinstance(value,tuple) else value
            if isfinite(t) and t>0:
                result[a,b]=Timing(t,t+excess[role],observed,direct)
        return result


def estimate(plan,book,group,field,sample):
    """Forecast a release set. An all-row minimum or maximum includes ties."""
    if sample.status!="complete":
        return None
    if plan.collective:
        spec=book.schema
        if (tuple(group)!=tuple(plan.order) or len(sample.outcome)!=len(group) or
                not all(spec.valid(spec.first,v) for v in sample.outcome)):
            return None
        keep=spec.released(group,dict(zip(group,sample.outcome)))
        return tuple(k in keep for k in group) if keep else None
    return project(plan,book.schema,group,field,sample)


def scenarios(work,options,age):
    from .prefix_history import signals
    p=work.plan
    group=work.group
    r=work.robot
    field=role(p,work.book.schema,group)
    history=r.costs.prior.get("two_views",())
    # The simulated flight is distinct from the recorded service history.
    # Earlier uninstrumented rows cannot tell how much time remains after write.
    spec=dict(options,require_write=True,use_older_clocks=False,balance_layouts=True)
    spec.pop("current_samples",None)
    def get(rows):
        samples,info=support(p,work.book.facts,group,field,rows,age,spec)
        if not samples or info["censored"] or info["age_from"]!="local-write":
            return {},info
        if len({v.block for v in samples["empirical"] if v.status=="complete"})<options["min_rows"]:
            return {},info
        return samples,info
    base,info=get(history)
    info["basis"]="pooled"
    if not r.costs.prior.get("stage_series") or len(group)!=1:
        return base,info
    from .phase_history import camera_rows
    source=camera_rows(dict(series=r.costs.prior["stage_series"]),work.book.schema)
    typed,audit=get(source)
    if not typed:
        return ({},audit) if audit.get("censored") else (base,info)
    # A distinct protocol is a stress panel. Never count it twice in
    # the original cohort or erase a censored case.
    if not base:
        if info["censored"]:
            return {},info
        return typed,dict(audit,basis="typed")
    base["matching-camera"]=[replace(x,key="typed-"+x.key) for x in typed["empirical"]]
    # Only match the exact, already received prefix in the same observation
    # order. Do not require a particular answer, route or following request.
    rows=[]
    current=work.book.facts
    conflicts=False
    for row in r.costs.prior.get("ordered_primary",()):
        if (row["field"]!=work.book.schema.name(p.order[0]) or
                not row["views"] or row["views"][-1:]!=group or tuple(row["views"])!=p.order):
            continue
        trace=row["trace"]
        data=trace["observations"]
        if (trace["scope"]!="instrument" or len(data)!=len(p.order)
                or any(q["scope"]!="instrument" for q in data)
                or any(q["status"]!="complete" or len(q["outcome"])!=1 for q in data[:-1])):
            continue
        signs=signals([q["outcome"][0] for q in data[:-1]],p,work.book.schema)
        if signs is None or any(current.get(k) is not sign for k,sign in zip(p.order[:-1],signs)):
            continue
        conflicts|=row["conflict"]
        rows.append(dict(field=field,n=1,block=row["block"],status=data[-1]["status"],
                         outcome=data[-1]["outcome"],duration=trace["duration"][-1],
                         write_s=trace["write_s"][-1]))
    matched,specific=get(rows)
    history=dict(info,basis="pooled-and-typed",typed=audit["blocks"],matching=specific["blocks"])
    if conflicts or specific["censored"]:
        return {},dict(history,basis="conflict-or-censored")
    if matched:
        matched["all-positions"]=[replace(x,key="pooled-"+x.key) for x in base["empirical"]]
        matched["matching-camera"]=base["matching-camera"]
        return matched,dict(specific,basis="same-visible-prefix",pooled=info["blocks"],typed=audit["blocks"])
    return base,history


def transfer_stress(calendar,groups,info,extra=False):
    """Prespecified sensitivity to transfer from another sensor protocol.

    Leave source data untouched. Only use observed signs on the instrument.
    A one-new-layout window is a sensitivity assumption, not a sample.
    """
    if (info.get("basis")!="same-visible-prefix" or not groups.get("all-positions")
            or not groups.get("matching-camera") or len(calendar.work.group)!=1
            or info.get("censored") or info.get("blocks",0)<calendar.opts["min_rows"]):
        return None,"insufficient-prefix"
    kept={k:v for k,v in groups.items() if k!="all-positions"}
    if not extra:
        return kept,"same-instrument"
    primary=kept["empirical"]
    signals={}
    for s in kept["matching-camera"]:
        if s.status!="complete":
            continue
        key=estimate(calendar.p,calendar.work.book,calendar.work.group,calendar.field,s)
        if key is not None and key in calendar.paths:
            signals.setdefault(key,s)
    if set(signals)!={(True,),(False,)}:
        return None,"missing-observed-sign"
    # Include a full block of mass, even if some historical layout's
    # surviving mass is smaller because an earlier sample already ended.
    for sign,s in sorted(signals.items()):
        for i,t in enumerate(sorted({v.duration for v in primary})):
            tag="unseen-%d-%d"%(int(sign[0]),i)
            kept[tag]=list(primary)+[replace(s,key=tag,block="stress",duration=t,weight=1.)]
    return kept,"one-new-layout"


def directions(work):
    """Possible futures are generated before any historical projection."""
    p=work.plan
    known=work.book.facts
    paths={}
    for world in p.active_bits(known):
        route=p.route(known,world,work.delayed)
        key=tuple(world[k] for k in work.group)
        if not route or route[0]!=work.group or key in paths:
            return {}
        paths[key]=route
    return paths


class Continuation:
    """A metered prefix and the first mandatory contact after the answer.

    A singleton reaches either H or the SAME authorized exposure at the same
    site. Later demands and their order remain on the signed work. For
    several simultaneously released sites compare every admissible first
    contact. The reference keeps all future overlap. Leave order-dependent
    final legs and serial time in the adverse estimate as well.
    """

    def __init__(self,work,edges,frame,opts,paths):
        self.work=work
        self.p=work.plan
        self.at=frame.at
        self.edges=edges
        self.paths=paths
        self.frame=frame
        self.opts=opts
        self.shot=median(work.robot.costs.shots)
        self.cache={}
        self.suffix={}
        self.risk={}
        self.follow={}
        self.sources=work.robot.costs.prior["two_views"]
        self.field=role(self.p,work.book.schema,work.group)
        self.age=0.

    def move(self,a,b,stress=False):
        if a==b:
            return 0.
        if (a,b) not in self.edges:
            raise LookupError((a,b))
        t=self.edges[a,b]
        return t.high if stress else t.seconds

    def service(self,group):
        sig=role(self.p,self.work.book.schema,group),len(group)
        if sig not in self.follow:
            entries=[r for r in self.sources if (r["field"],r["n"])==sig]
            ok=[r for r in entries if r["status"]=="complete"]
            # Unsupported clocks receive no overlap benefit. The caller
            # still pays the full service limit and its risk on both paths.
            enough=len({r["block"] for r in ok})>=self.opts["min_rows"]
            self.follow[sig]=median(r["duration"] for r in ok) if enough else self.opts["service_bound"]
            self.risk[sig]=1.-len(ok)/len(entries) if entries else 1.
        return self.follow[sig],self.risk[sig]

    def suffixes(self,route):
        if route not in self.suffix:
            later=route[1:]
            duties=tuple(k for step in later for k in step)
            if not duties:
                self.suffix[route]=((("H",0.,0.),),1.)
                return self.suffix[route]
            alive=1.
            reads=[]
            for step in later:
                charge,failure=self.service(step)
                reads.append(charge)
                alive=max(0.,alive-failure)
            # A released order may change. Keep every first contact and
            # bound the serial vs fully overlapped continuation per order.
            options=[]
            variants=permutations(duties) if self.p.follow_open else (duties,)
            for order in variants:
                movement=sum(self.move(a,b) for a,b in zip(order,order[1:]))
                movement+=(len(order)-1)*self.shot
                home=self.move(order[-1],"H")
                credit=0. if len(reads)==1 else min(movement,sum(reads[:-1]))
                upper=movement+sum(reads)+home
                options.append((order[0],upper-credit,upper))
            self.suffix[route]=tuple(options),alive
        return self.suffix[route]

    def contact(self,mode,first,residual,stress):
        """Time through the next exposure, or through H if nothing is due."""
        if mode=="W":
            return residual+self.move(self.at,first,stress)+(first!="H")*self.shot
        target=opposite(self.at) if mode=="P" else mode
        travel=self.move(self.at,target,stress)
        # Any uninterrupted P gets its shutter if the service is still open.
        held=mode=="P" and travel<residual
        clock=max(residual,travel+held*self.shot)
        return clock+self.move(target,first,stress)+(first!="H" and
                                                  not (first==target and held))*self.shot

    def path(self,mode,route,residual,stress=False):
        variants,alive=self.suffixes(route)
        low,high=float("inf"),0.
        for first,lo,hi in variants:
            t=self.contact(mode,first,residual,stress)
            low=min(low,t+lo)
            high=max(high,t+hi)
        horizon=self.frame.seconds
        a,b=min(low,horizon),min(high,horizon)
        return Price(a*alive+(1.-alive)*horizon,b*alive+(1.-alive)*horizon,
                     1.-alive*int(low<=horizon),1.-alive*int(high<=horizon))

    def repair(self,mode):
        if mode=="W":
            return 0.
        mid=opposite(self.at) if mode=="P" else mode
        return self.move(self.at,mid,True)+self.move(mid,self.at,True)

    def evaluate(self,mode,sample,*,uniform=False,stress=False,optimistic=False):
        key=(mode,sample.key,uniform,stress,optimistic)
        if key in self.cache:
            return self.cache[key]
        horizon=self.frame.seconds
        seconds=sample.duration-self.age
        if seconds<=0:
            raise ValueError("Future time used in a pending sample")
        if sample.status in ("unresolved","handoff"):
            # A reserved recheck is not a successful reading. There is
            # no time or correctness guarantee on a further ordinary reply.
            # Even an available clarification can still time out.
            result=Price(min(horizon,seconds),horizon,0.,1.)
        elif sample.status!="complete":
            result=Price(horizon,horizon,1.,1.)
        else:
            bits=estimate(self.p,self.work.book,self.work.group,self.field,sample)
            if bits is None or bits not in self.paths:
                raise LookupError("No compatible empirical outcome")
            alternatives={bits}
            if uniform and len(bits)>1:
                alternatives=set(permutations(bits))
            costs=[self.path(mode,self.paths[x],seconds,stress) for x in alternatives]
            n=len(costs)
            def average(k):
                return sum(getattr(q,k) for q in costs)/n
            low,high=average("lower"),average("upper")
            if optimistic:
                low=high=(low+high)*.5
            result=Price(low,high,average("failure_low"),average("failure_high"))
        self.cache[key]=result
        return result


def rank(calendar,variants,groups,age,ref,until,*,generic=False):
    """Same decisions and costs, empirical mean versus adverse windows."""
    if not groups or not variants or ref not in variants or "W" not in variants:
        return None
    calendar.age=age
    principal=[v for v in variants if v!=ref]
    if not principal:
        return dict(selected=ref,scores={},why="only-certified-plan")
    cfg=calendar.opts
    if generic:
        # Full empirical choice, with no adverse-window filter.
        cohort=groups["empirical"]
        def expected(k):
            scores=[(s,calendar.evaluate(k,s,optimistic=True)) for s in cohort]
            mass=sum(s.weight for s,_ in scores)
            return (sum(s.weight*p.failure_high for s,p in scores)/mass,
                    sum(s.weight*p.upper for s,p in scores)/mass,k!=ref,k)
        stats={k:expected(k) for k in variants}
        if perf_counter()>=until:
            return None
        return dict(selected=min(stats,key=stats.get),scores=stats,why="full-mean")
    def compare(reference,alts,distribution,**flags):
        def cost(k,s):
            if perf_counter()>=until:
                raise TimeoutError("Position estimate expired")
            return calendar.evaluate(k,s,**flags)
        return choose(reference,alts,distribution,cost,
                     margin=cfg["margin"],max_risk=0.,overhead=cfg["compute_ms"]*.001)["scores"]
    all_scores=defaultdict(dict)
    for comparison in dict.fromkeys((ref,"W")):
        candidates=[s for s in principal if s!=comparison]
        if not candidates:
            continue
        results=compare(comparison,candidates,groups)
        tests={"history":results}
        for label,kw in (("slow-leg",dict(stress=True)),("layout",dict(uniform=True))):
            if label=="layout" and len(calendar.work.group)==1:
                continue
            tests[label]=compare(comparison,candidates,{"empirical":groups["empirical"]},**kw)
        for name,table in tests.items():
            for k,v in table.items():
                all_scores[k][comparison+"/"+name]=v
    evaluated={k:dict(low=min(t["gain_s"] for t in values.values()),
                 high_risk=max(t["risk_delta"] for t in values.values()),
                 accepted=all(v["accepted"] for v in values.values()),
                 controlling=min(values,key=lambda w:values[w]["gain_s"])) for k,values in all_scores.items()}
    winners=[k for k,v in evaluated.items() if v["accepted"]]
    best=min(winners,key=lambda k:(-evaluated[k]["low"],k)) if winners else ref
    return dict(selected=best,why="supported" if winners else "preserve",scores=evaluated)
