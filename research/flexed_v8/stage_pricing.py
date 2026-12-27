"""V8 V. Price only work not yet executed, on a fixed historical support.

The controlled tests provide a declared synthetic service panel. A new
real packet cannot inherit that declaration. Unknown support is a veto.
The decision function never receives the emulator or its true profile.
"""
from dataclasses import dataclass,replace
from math import isfinite
from statistics import mean
from time import perf_counter

from .capacity_cost import Edit,Job,Route,Service,finish,return_path
from .conditional_choice import Prefix,reserve
from .dual_sensor import opposite
from .staged import Staged,routes


@dataclass(frozen=True)
class Panel:
    scope: object
    sites: tuple
    cut: int
    width: int
    history: tuple
    forecast: object
    mode: str="experience"
    lead: str="G"
    allow_mix: bool=False
    margin: float=.29
    synthetic: bool=True
    loss: float=0.

    def __post_init__(self):
        if (not self.scope or self.mode not in ("experience","wait","prefetch","forward","serial",
                                              "generic","separate","combine","sensitive")
                or self.lead not in ("W","P","G") or not self.forecast
                or not 0<=self.loss<=1 or not 0<=self.margin<720
                or len(self.forecast.coordinates)!=len(self.sites)
                or self.scope.camera.max_surveys!=self.width
                or not self.width<len(self.sites)<=2*self.width):
            raise ValueError("Unmatched historical panel")
        self.job()

    def job(self):
        return Job(self.sites,self.cut,self.width,getattr(self.scope.camera,"precollect",False),
                   self.scope.camera.collective)


def pack(panel,variants,facts,here,held,until):
    """Ask earlier released details separately, in a mixed packet or on return.

    A common prefix cancels; the unaltered reference continues straight
    to the remaining mandatory sweep. No future detail supplied by that
    sweep can also be the input of this candidate service.
    """
    keep=Edit("W")
    if panel.mode in ("separate","combine"):
        both=[v for v in variants if v.kind==panel.mode and (v.kind!="combine" or panel.allow_mix)]
        return (max(both,key=lambda x:len(x.early)) if both else keep),{}
    job=panel.job()
    if (len(variants)<2 or not panel.history or job.collective
            or panel.mode not in ("experience","generic","sensitive")):
        return keep,{}
    variants=tuple(x for x in variants if panel.allow_mix or x.kind!="combine")
    scores={a:[] for a in variants}
    observed=tuple(facts[k] for k in job.head)
    pending=list(panel.forecast.tails(observed))
    for profile in panel.history:
        raw={v:0. for v in variants}
        for future,p in pending:
            if perf_counter()>=until:
                return keep,{"veto":"calculation-limit"}
            for item in variants:
                r=Route(profile)
                r.at,r.now,r.shot=here,0.,held
                try:
                    cost=finish(job,r,facts,item,dict(zip(job.tail,future))).now
                except (KeyError,ValueError):
                    return keep,{"veto":"missing-or-changed-role"}
                raw[item]+=cost*p
        for v in variants:
            gain=raw[keep]-raw[v]
            scores[v].append(gain-max(0.,gain)*panel.loss)
    prices={a:min(v) for a,v in scores.items()}
    best=max(prices,key=prices.get)
    return (best if prices[best]>panel.margin else keep),{k.label:v for k,v in prices.items()}


def stage_price(panel,plan,known,group,targets,age,here,until):
    """Condition duration on surviving the upload and the observed wait.

    The returned optional detail, if wrong, is bypassed from the actual
    pose. Non-optional released work is charged exactly once.
    """
    if not panel.history or set(plan.head)-set(known) or plan.collective:
        return {},{}
    prefix=tuple(known[k] for k in plan.head)
    possibilities=tuple(panel.forecast.tails(prefix))
    clock_rows=[]
    for profile in panel.history:
        try:
            service=profile.readable(group)
        except KeyError:
            return {},{}
        left=service.seconds-service.write-age
        if left>0.:
            clock_rows.append((profile,left))
    if not clock_rows:
        return {},{}
    scores={k:[] for k in targets}
    for profile,left in clock_rows:
        expected={k:0. for k in targets}
        for tail,p in possibilities:
            if perf_counter()>=until:
                return {},{"veto":"calculation-limit"}
            state=dict(known,**dict(zip(plan.tail,tail)))
            served=set(known)|set(group)
            due=[k for k in plan.follow if k not in served and state.get(opposite(k)) is True]
            for mode,site in targets.items():
                route=Route(profile)
                route.at,route.now,route.shot=here,0.,True
                moved=route.in_flight(Service(left,0.),site)
                try:
                    answer=return_path(route,here,list(due),plan.width,site if moved else "")
                except (KeyError,ValueError):
                    return {},{}
                expected[mode]+=p*answer.now
        for k in scores:
            gain=expected["W"]-expected[k]
            scores[k].append(gain-max(0.,gain)*panel.loss)
    # Every pressure window is based on past clocks, never the active
    # service's actual end. The pooled comparison is a diagnostic only.
    low={k:min(v) for k,v in scores.items()}
    return low,dict(eligible=len(clock_rows),next_probability=panel.forecast.probability(prefix),
                    low=low,mean={k:mean(v) for k,v in scores.items()})


def pending(work,known,frame,signal,stored,start,now):
    panel=work.robot.staged
    r=work.robot
    opt=work.loop.options
    live=replace(work.frame(pending=True),sends=frame.sends)
    plan=work.plan
    group=work.group
    until=start+opt["compute_ms"]*.001
    write=getattr(signal,"written_at",None)
    age=now-write if write is not None else -1.
    quote=dict(selected="W",at=live.at,delayed=work.delayed,visible=tuple(sorted(known.items())),
               current_group=group,elapsed=age)
    def done(why):
        quote.update(why=why,compute_s=perf_counter()-start)
        if perf_counter()>=until:
            quote.update(selected="W",why="calculation-limit")
        return quote,now+(until-start)
    if (not isinstance(plan,Staged) or not panel or not work.valid() or r.timing_scope!=panel.scope
            or not panel.scope.parallel or not panel.history or write is None
            or not isfinite(age) or not signal.sent_at<=write<=now or stored or live.at!=group[-1]
            or work.book.facts!=known or panel.mode=="serial" or opt.get("disable_forward")
            or not opt.get("require_write")):
        return done("ineligible")
    targets={"W":""}
    mode="W"
    if group==plan.head and not known:
        target=plan.tail[0]
        if panel.lead=="P" and getattr(work.book.schema,"precollect",False):
            targets["P"]=opposite(group[-1])
        targets["G"]=target
        mode=panel.lead
    elif set(group)<=set(plan.follow):
        # All unasked obligations predate this service. No observation in
        # flight is a condition for the proposed next movement.
        if set(plan.order)<=set(known):
            pending=[k for k in plan.follow if k not in group and k not in known
                     and known.get(opposite(k)) is True]
        else:
            pending=list(plan.tail) if group==plan.ahead else []
        if pending:
            targets["G"]=pending[0]
            mode="G"
    elif set(plan.tail)<=set(group) and not plan.collective and not set(plan.tail)&set(known):
        nearest=opposite(plan.tail[-1])
        if getattr(work.book.schema,"precollect",False) and not opt.get("disable_material"):
            targets["P"]=nearest
        due=[k for k in plan.follow if k not in group and k not in known
             and known.get(opposite(k)) is True]
        if due and not opt.get("disable_known"):
            targets["G"]=due[0]
        targets={m:k for m,k in targets.items() if not k or r.single_leg(k)}
        if panel.mode in ("experience","generic","sensitive"):
            evaluate=stage_price
            if panel.mode=="generic":
                from .stage_enum import enumerate_actions
                evaluate=enumerate_actions
            scores,info=evaluate(panel,plan,known,group,targets,age,live.at,until)
            quote["history"]=info
            if panel.mode=="sensitive":
                scores=info.get("mean",{})
            if scores:
                best=max(scores,key=scores.get)
                if scores[best]>panel.margin:
                    mode=best
        elif panel.mode=="prefetch":
            mode="P" if "P" in targets else "G" if "G" in targets else "W"
        elif panel.mode=="forward":
            mode="G" if "G" in targets else "W"
    quote.update(options=tuple(targets))
    if mode=="W" or mode not in targets:
        return done("preserve")
    target=targets[mode]
    if (mode=="P" and opt.get("disable_material") or target in group or target in known
            or mode=="G" and not work.book.permits(target)
            or not r.single_leg(target) or not r.may_capture(target)):
        return done("release-or-leg")
    updated=plan
    if (target in plan.follow and group!=plan.head and set(plan.tail)<=set(group)
            and plan.follow[0]!=target):
        order=(target,)+tuple(k for k in plan.follow if k!=target)
        updated=replace(plan,follow=order)
        if mode=="G":
            if not opt.get("serve_known"):
                return done("no-reordering-permission")
            quote["return_order"]=order
    witness=routes(updated,known)
    if not all(route[0]==group for route in witness):
        return done("pending-group-changed")
    check=reserve(witness,live,r.flight.goals,opt,Prefix(mode,(target,),True),until=until)
    quote["proof"]=check
    if (not check["ok"] or not work.valid() or work.book.facts!=known
            or check["seconds"]>work.frame().seconds or check["motion"]>work.frame().motion):
        return done("joint-limit")
    quote.update(selected="G-defer-known" if "return_order" in quote else mode,target=target,visits=(target,))
    return done("joint-remainder")
