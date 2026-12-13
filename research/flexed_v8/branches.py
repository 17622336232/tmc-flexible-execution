"""V8 local orders for an actual pending field, a conditional side and a required stop.

The actions are constructed from earlier, validated proposals. This bounded
case requires three distinct poses and a single unresolved Boolean. Read the
required stop first (G) and revisit if needed, capture the conditional side
first (P), or retain the serial continuation (W). A failed first judgment
allows one return to the source for a fresh check. No waypoint is inferred
from the grading contract or the house identifier.
"""
from dataclasses import dataclass,asdict,replace
from itertools import product
from math import isfinite
from statistics import median
from time import perf_counter

from .evidence import HEADINGS
from .experience import Sample,Price,choose,windows,survival,entry_stress
from .proof import Segment,Load,Limits,certify,common_prefix
from .schedule import Clock

@dataclass(frozen=True)
class Branch:
    current: str
    optional: str
    required: str
    trigger: str
    wanted: bool
    conditional_fields: tuple
    required_fields: tuple
    allow_optional: bool
    allow_required: bool

    def target(self,mode):
        return {"W":self.current,"P":self.optional,"G":self.required,"D":self.required}[mode]

    def permitted(self,mode):
        return {"W":True,"P":self.allow_optional,"G":self.allow_required,"D":self.allow_required}.get(mode,False)


def discover_branch(ledger,view):
    if not ledger or view not in HEADINGS or ledger.unbound or ledger.conflict:
        return None
    work=ledger.contract.remaining(ledger.facts)
    if not work or set(work)!=set(ledger.active()):
        return None
    if any(q.gate!=q.report_gate or q.fresh_after or q.view not in HEADINGS for q in work):
        return None
    here=[q for q in work if q.view==view]
    if len(here)!=1 or not here[0].permits("read",ledger.facts):
        return None
    others=[q for q in work if q.view!=view]
    conditional=[q for q in others if q.gate and q.gate[0]==here[0].name]
    required=[q for q in others if q.permits("read",ledger.facts)]
    if (not conditional or not required or len(conditional)+len(required)!=len(others)
            or len({q.gate for q in conditional})>1 or len({q.view for q in conditional})>1
            or len({q.view for q in required})>1):
        return None
    p,b=conditional[0].view,required[0].view
    # One verified field per new photo in this empirical cost stratum.
    # Do not silently price additional or shared reads as another singleton.
    if p==b or ledger.contract.finish!=b or len(required)!=1 or len(conditional)!=1:
        return None
    if any(photo.view in (p,b) for photo in ledger.photos.values()):
        return None
    def allowed(rows):
        return all(q.allow_early and q.permits("photo",ledger.facts)
                   and q.permits("move",ledger.facts) for q in rows)
    return Branch(view,p,b,here[0].name,conditional[0].gate[1],
                  tuple(q.name for q in conditional),tuple(q.name for q in required),
                  allowed(conditional),allowed(required))


@dataclass(frozen=True)
class Durations:
    motion: dict
    photo: float
    service: float
    verify: float
    repeat: dict

    def move(self,a,b,visited):
        if a==b:
            return 0.
        if b in visited and a+b in self.repeat:
            return self.repeat[a+b]
        return self.motion[a+b]


def simulate(branch,mode,answer,remaining,q,*,reserve_terminal=True):
    """Single body, one in-flight slot. Answer in {Y, N, ?Y, ?N} refers to
    whether the conditional work is owed. The second bit is observable
    only after one recovery. No early change of motion at a hidden outcome.
    """
    if not branch.permitted(mode) or answer not in ("Y","N","?Y","?N"):
        raise ValueError("Unsupported branch")
    c=Clock()
    pose=branch.current
    visited={pose}
    def visit(dest,after):
        nonlocal pose
        if pose!=dest:
            c.do("move",dest,q.move(pose,dest,visited),after)
            visited.add(dest)
            pose=dest
    def read(which,after,held=False):
        visit(which,after)
        if not held:
            c.do("photo",which,q.photo,after)
        return c.do("model",which,q.service,max(after,c.body))+q.verify
    if mode=="D":
        # Move before sending. The independently authorised required image
        # and an existing source for the gate share this *future* dispatch.
        # No part of this movement is counted as hiding model service.
        visit(branch.required,0.)
        c.do("photo",branch.required,q.photo)
        ready=c.do("model","gate+required",remaining,c.body)+q.verify
        receipts=[(ready,"gate+required",answer[0])]
        if answer.startswith("?"):
            # Charge a complete source recheck and the mandatory image
            # again if either response was incomplete. This covers both
            # missing fields, while allowing an existing one to survive.
            ready=read(branch.current,ready)
            receipts.append((ready,"gate-recheck",answer[1]))
            if answer.endswith("Y"):
                ready=read(branch.optional,ready)
            ready=read(branch.required,ready)
        elif answer=="Y":
            ready=read(branch.optional,ready)
            visit(branch.required,ready)
            if reserve_terminal:
                ready=read(branch.required,ready)
        return c,max(ready,c.body),receipts
    ready=c.do("model","gate",remaining)+q.verify
    receipts=[(ready,"gate",answer[0])]
    held=None
    if mode!="W":
        visit(branch.target(mode),0.)
        if c.body<ready:
            c.do("photo",pose,q.photo)
            held=pose
    missing=answer.startswith("?")
    if missing:
        # A missing trigger leaves the optional duty unresolved. Rejoin at
        # the source. Discard the speculative shot for this recovery.
        ready=read(branch.current,ready)
        receipts.append((ready,"gate-recheck",answer[1]))
        held=None
    order=[branch.required]
    if answer.endswith("Y"):
        order.insert(1 if mode=="G" and not missing else 0,branch.optional)
    for view in order:
        ready=read(view,ready,held==view)
    final_move=pose!=branch.required
    visit(branch.required,ready)
    # A turn without its complete, evidence-bound draft returns to the
    # ordinary GPT loop for a fresh image and final submission. Budget it
    # unless the handoff is already secured. This can change the decision.
    if final_move and reserve_terminal:
        ready=read(branch.required,ready)
    return c,max(ready,c.body),receipts


def witness(branch,mode,state,opts,until):
    if not branch.permitted(mode):
        return dict(admitted=False,reason="collection-permission",bound=None,leaves=[])
    travel={a+b:abs(HEADINGS[a]-HEADINGS[b])*opts["turn_limit"] for a,b in product(HEADINGS,repeat=2)}
    maximum=opts["service_limit"]
    hard=Durations(travel,opts["shutter_limit"],maximum,opts["check_limit"],{})
    paths=[]
    loads={}
    for outcome in ("N","Y","?N","?Y"):
        trials=[]
        for duration in (0.,maximum):
            clock,elapsed,receipts=simulate(branch,mode,outcome,duration,hard)
            paths.append((receipts,[(a,k,tag) for a,b,k,tag in clock.spans]))
            trials.append((elapsed,sum(k=="model" for a,b,k,name in clock.spans)))
        # At the arrival boundary the shutter may already have started. Use
        # the later of the two resource clocks and charge an extra guard,
        # even though an early receipt can suppress the exposure.
        loads[(outcome,)]=Load(max(x[0] for x in trials)+opts["shutter_limit"],
            sends=max(x[1] for x in trials),exit=branch.required)
    if not common_prefix(paths):
        return dict(admitted=False,reason="observable-history",bound=None,leaves=[])
    segment=Segment("joint-conditional-return",("receipt",),loads,entry=branch.current,exit=branch.required)
    proof=certify((segment,),{"receipt":("N","Y","?N","?Y")},{"receipt":0.},
            Limits(state["remaining"],sends=state["sends"],origin=branch.current,destination=branch.required),
            prefix=Load(opts["check_limit"],exit=branch.current),until=until)
    return dict(admitted=proof.admitted,reason=proof.reason,bound=proof.bound if isfinite(proof.bound) else None,
                leaves=proof.leaves)


def population(branch,history,state,opts):
    """Preserve paired time and returned Boolean within each stratum. Repeated
    views of an exposed object are not independent observations of prevalence.
    No sample from the current run enters this table.
    """
    at=state.get("elapsed",0.)
    samples=history["medium"]
    if (not samples or any(not x["ok"] for x in samples)
            or history["archival_motion"]["fail"]):
        return {},{}
    times=[x["duration"] for x in samples]
    target=[x["duration"] for x in samples if x["n"]==state["images"]]
    if len(target)<opts["min_medium"]:
        return {},{}
    level=median(target)
    if sum(x>at for x in target)<opts["min_medium"]:
        return {},{}
    def observed(key):
        rows=[x for x in history.get(key,[]) if branch.trigger in x["answers"]
              and x["views"].get(branch.trigger)==branch.current]
        if not rows:
            return []
        raw=median(x["seconds"] for x in rows)
        if raw<=0:
            return []
        pool=[Sample(key+str(x["key"]),str(x["block"]),x["seconds"]*level/raw,
               ("Y" if x["answers"][branch.trigger] is branch.wanted else "N",)) for x in rows]
        alive,_=survival(pool,at)
        return [Sample(x.key,x.block,x.duration-at,x.outcome) for x in alive]
    primary=observed("medium_events")
    if len(primary)<opts["min_trigger"] or len({s.block for s in primary})<2:
        return {},{}
    groups=windows(primary,n=opts["resamples"],minimum=opts["min_trigger"])
    legacy=observed("latest_events")
    if len(legacy)>=opts["min_trigger"]:
        groups["transferred-max"]=legacy
    base=median(x.duration for x in primary)
    shortest=min(x-at for x in target if x>at)
    facts=sum(x.outcome==("Y",) for x in primary)/len(primary)
    # Retain a contrary answer and one possible recovery even if all
    # observed judgments agree. Outage is capped on both arms.
    status=history["legacy_status"]
    outage=1.-status.get("complete",0)/max(1,sum(status.values()))
    for group,duration,weight in (("fast-and-shifted",shortest,0.),("miss-and-outage",base,outage)):
        p=.75*facts+.25*(1.-facts)
        groups[group]=[Sample(group+answer,group,duration,(answer,),weight=w*(1.-weight))
                       for answer,w in (("Y",p*.9),("N",(1-p)*.9),("?Y",p*.10),("?N",(1-p)*.10)) if w and weight<1]
        if weight>0:
            groups[group].append(Sample(group+"out",group,duration,("failure",),weight=weight))
    return groups,dict(n=len(primary),blocks=len({x.block for x in primary}),activation=facts,
                       remaining_s=base,service_s=median(times),reference_count=len(legacy))


def decide(branch,history,state,opts,method,prices,start,until,*,mixed=False):
    """Selection is versus the retained serial route, charging every return."""
    modes=["W"]
    if method!="without-early":
        modes.append("P")
    if method!="without-defer":
        modes.append("G")
    sources=[x for x in history.get("joint_history",[])
             if x["n"]==2 and x["views"]==sorted([branch.current,branch.required])]
    has_quality=(len({x["block"] for x in sources})>=opts["min_pair"]
                 and all(x["complete"] and 0<x["seconds"]<=opts["service_limit"] for x in sources))
    if mixed and method!="without-defer":
        modes.append("D")
    valid={m:witness(branch,m,({**state,"remaining":state["remaining"]-opts["shutter_limit"]}
                                if mixed and m!="D" else state),opts,until) for m in modes}
    if history.get("entry_stress",{}).get("physical_only"):
        # Verify service exposure in each possible branch, before any
        # history-based ranking. G can need another final reporting call.
        # D changes the content and timing of the imminent dispatch.
        for mode in modes[1:]:
            if not valid[mode]["admitted"]:
                continue
            extra=(mode=="D" or any(
                sum(k=="model" for _,_,k,_ in simulate(branch,mode,y,d,prices)[0].spans)>
                sum(k=="model" for _,_,k,_ in simulate(branch,"W",y,d,prices)[0].spans)
                for y,d in product(("N","Y","?N","?Y"),(0.,opts["service_limit"]))))
            if extra:
                valid[mode].update(admitted=False,reason="unverified-additional-service")
    admitted=[m for m in modes if valid[m]["admitted"]]
    result=dict(selected="W",why="unverified-handoff",scores={})
    support={}
    if method=="common":
        result.update(why="schedule-disabled")
    elif "W" in admitted and len(admitted)>1:
        groups,support=population(branch,history,state,opts)
        # Keep within-trajectory motion and shutter variation. Each
        # availability group tests the same mission alternatives against
        # the same older trace, filling only unobserved legs from the pool.
        # This does not assume a faster re-visit than the initial visit.
        motion_groups={}
        if groups:
            for i,tour in enumerate(history.get("tours",[])[-opts.get("max_tours",16):]):
                key="tour-%03d"%i
                q=replace(prices,motion={**prices.motion,**tour["moves"]},
                          repeat={**prices.repeat,**tour["revisits"]},photo=median(tour["captures"]))
                scenario=[]
                for x in groups["miss-and-outage"]:
                    copy=replace(x,key=key+"-"+x.key)
                    motion_groups[copy.key]=q
                    scenario.append(copy)
                groups[key]=scenario
            support["motion_groups"]=sum(k.startswith("tour-") for k in groups)
        if mixed and has_quality and groups:
            # Joint and separate interpretations have distinct clocks. Use
            # the slowest joint response plus the frozen inflation penalty
            # in stress cohorts. An unknown reply keeps its repair cost.
            support["mixed_samples"]=len(sources)
            support["failed_other_shapes"]=sum(not y["complete"] for y in history["joint_history"]
                                                if y not in sources)
            support["pair_median"]=median(x["seconds"] for x in sources)
            support["pair_stress"]=max(x["seconds"] for x in sources)*opts["pair_inflation"]
        def priced(m,x):
            if x.outcome[0]=="failure":
                return Price(state["remaining"],state["remaining"],1.,1.)
            q=motion_groups.get(x.key,prices)
            duration=x.duration
            if m=="D":
                if not has_quality:
                    return Price.unknown(state["remaining"])
                stress=x.key.startswith(("tour-","fast-and-shifted","miss-and-outage"))
                duration=support["pair_stress" if stress else "pair_median"]
            _,t,_=simulate(branch,m,x.outcome[0],duration,q,
                           reserve_terminal=method!="optimistic-terminal")
            if mixed and m!="D":
                # The normal record action obtains another frame at the
                # source before its next service.
                t+=q.photo
            total=min(state["remaining"],t)
            fail=float(t>state["remaining"])
            return entry_stress(Price(total,total,fail,fail),history,state["remaining"])
        if method=="without-history":
            result.update(selected=next(m for m in admitted if m!="W"),why="earliest-eligible")
        else:
            result=choose("W",admitted,groups,priced,margin=opts["margin"],max_risk=opts["risk"],
                          overhead=opts["compute_ms"]/1000,
                          quality={"W":True,"G":True,"P":True,"D":has_quality})
            if mixed and result["selected"]=="D":
                # Existing simultaneous work remains an alternative. Allow
                # postponement only with positive paired value against it.
                baseline=choose("W",[m for m in admitted if m!="D"],groups,priced,
                    margin=opts["margin"],max_risk=opts["risk"],overhead=opts["compute_ms"]/1000)
                reference=baseline["selected"]
                check=choose(reference,["D"],groups,priced,margin=opts["margin"],
                             max_risk=opts["risk"],overhead=opts["compute_ms"]/1000)
                result.update(reference=reference,against_reference=check["scores"]["D"])
                if check["selected"]!="D":
                    result.update(selected=reference,why="preserve-existing-order")
    elif "W" in admitted:
        result.update(why="no-legal-alternative")
    if perf_counter()>until:
        result.update(selected="W",why="budget-expired")
    picked=result.pop("selected")
    if picked in ("P","G"):
        valid["advance"]=valid[picked]
    return dict(**result,selected={"W":"wait","D":"defer"}.get(picked,"advance"),branch_order=picked,
                proof=valid,tail=dict(target=branch.target(picked),return_only=False,branch=asdict(branch)),
                prices=asdict(prices),terminal_reservation=method!="optimistic-terminal",
                entry_stress=history.get("entry_stress"),
                samples=support,compute_ms=(perf_counter()-start)*1000)
