"""V8 conditional schedules for a row of published service bays.

The proposal comes from an ordinary controller response. Only the physical
service vocabulary, never the simulated list of faults or identities, enters
this module. The runtime enforces acquisition permissions independently.
"""
from dataclasses import dataclass
from itertools import product
from math import dist, isfinite, inf
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from .experience import Sample, Price, survival, windows, choose
from .proof import Load, Segment, Limits, certify


def detail(site):
    return "D"+site[1:]


def shell(site):
    return "S"+site[1:]


def field(site):
    return "cracked" if site.startswith("S") else "asset_id"


def proposal(work, sites, released=(), *, rule="cracked"):
    """Only accept a closed list from a real reply that covers the published scope."""
    if not isinstance(work,dict) or work.get("detail_if")!=rule or work.get("finish")!="H":
        return ()
    sweep=work.get("sweep")
    if (not isinstance(sweep,list) or not all(type(k) is str for k in sweep)
            or len(sweep)!=len(set(sweep))):
        return ()
    # A controller may restate an already released detail in a later
    # proposal. D does not replace S and this field never creates release.
    extras=set(sweep)-set(sites)
    if extras-set(released) or set(sweep)-extras!=set(sites):
        return ()
    return tuple(k for k in sweep if k in sites)


def fields_in(row, sites):
    if not isinstance(row,dict) or row.get("object_id") not in sites:
        return []
    facts=row.get("facts")
    if not isinstance(facts,dict):
        return []
    k=row["object_id"]
    out=[]
    for name,v in facts.items():
        if name=="cracked" and type(v) is bool:
            out.append((k,v))
        if name=="asset_id" and isinstance(v,str) and v.strip():
            out.append((detail(k),v))
    return out


def claims(reply):
    if not isinstance(reply,dict):
        return []
    report=reply.get("report")
    sources=[reply.get("records")]
    if isinstance(report,dict):
        sources.append(report.get("records"))
    return [r for records in sources if isinstance(records,list) for r in records if isinstance(r,dict)]


class Ledger:
    """Live permission and evidence state. No receipt can authorize its own inputs."""
    def __init__(self,sites,epoch,*,schema=None):
        self.schema=schema
        self.sites=tuple(sites)
        self.epoch=epoch
        self.rows={}
        self.released={}
        self.conflict=set()
        self.violations=[]
        self.offer=()

    def name(self,k):
        return self.schema.name(k) if self.schema else field(k)

    @property
    def collective(self):
        return bool(self.schema and self.schema.collective)

    @property
    def measurements(self):
        return {k:r["facts"][self.name(k)] for k,r in self.rows.items() if k not in self.conflict}

    @property
    def facts(self):
        values=self.measurements
        if self.collective:
            # A present S key is a real measurement. The associated bit means
            # *currently authorized*. Before the last receipt all bits are off.
            permitted=self.schema.released(self.sites,values)
            return {k:(k in permitted if k in self.sites else self.schema.state_value(k,v))
                    for k,v in values.items()}
        return {k:self.schema.state_value(k,v) for k,v in values.items()} if self.schema else values

    def continuations(self):
        # The sole terminal branch for a one-pass survey contains no
        # follow-up visits. The final result still has to precede return.
        if getattr(self.schema,"survey_only",False) and not self.conflict and not self.violations:
            return ((),)
        if not self.collective or self.conflict or self.violations:
            return ()
        from .collective import possibilities
        return possibilities(self.sites,self.measurements,self.schema.op)

    def verified_records(self,rep):
        """Honor include_verified only when every explicit row agrees with the closed ledger."""
        if (not isinstance(rep,dict) or rep.get("outcome")!="accepted"
                or rep.get("include_verified") is not True or not self.permits("H")
                or self.violations or self.conflict):
            return None
        records=rep.get("records")
        if records is None or records==[]:
            return list(self.rows.values())
        if not self.schema or not isinstance(records,list) or len(records)>len(self.rows):
            return None
        seen=set()
        for row in records:
            if getattr(self.schema,"accept_asset_ref",False):
                row=self.schema.submitted(row,self)
            fields=self.schema.fields(row,self.sites)
            if len(fields)!=1:
                return None
            key,_=fields[0]
            expected=self.rows.get(key)
            if (not expected or key in seen or set(row)-set(expected)-{"note"}
                    or "note" in row and not isinstance(row["note"],str)
                    or any(row.get(k)!=v for k,v in expected.items())):
                return None
            seen.add(key)
        # The explicit grant includes *all* verified rows, even if the model
        # repeats a subset to attach notes. Do not infer authorization from
        # the subset itself, and never replace its source or field values.
        return records+[row for key,row in self.rows.items() if key not in seen]

    @property
    def outstanding(self):
        return self.remaining(self.facts)

    def remaining(self,state):
        if getattr(self.schema,"single_target",False):
            if self.schema.match(self):
                return []
            unobserved=[k for k in self.offer or self.sites if k not in self.facts]
            return [SimpleNamespace(name=k) for k in unobserved or [self.schema.target]]
        missing=[]
        for k in self.offer or self.sites:
            if k not in state:
                missing.append(k)
            elif (not getattr(self.schema,"survey_only",False)
                  and state[k] is True and detail(k) not in state):
                missing.append(detail(k))
        return [SimpleNamespace(name=k) for k in missing]

    finish="H"

    def permits(self,k):
        if k=="H":
            return not self.outstanding and not self.conflict
        if k in self.sites:
            return True
        return bool(isinstance(k,str) and k.startswith("D") and
                    shell(k) in self.sites and self.facts.get(shell(k)) is True)

    def accept(self,reply,shown,received):
        """shown maps only image ids attached to this request to measured metadata."""
        if getattr(self,"strict_claims",False):
            from .filter_proof import clean_claims
            if not clean_claims(self,reply):
                return []
        work=reply.get("work") if isinstance(reply,dict) else None
        if work is not None:
            allowed=[detail(k) for k in self.sites if self.permits(detail(k))]
            self.offer=proposal(work,self.sites,allowed,rule=self.schema.rule if self.schema else "cracked")
        old=self.facts
        accepted=[]
        for row in claims(reply):
            if getattr(self.schema,"accept_asset_ref",False):
                row=self.schema.source_row(row,shown)
            src=row.get("evidence_image_id")
            if not isinstance(src,str):
                continue
            if self.schema and isinstance(row.get("facts"),dict) and self.schema.second in row["facts"]:
                key=row.get("object_id")
                if not isinstance(key,str) or not key.startswith("D") or old.get(shell(key)) is not True:
                    self.violations.append(["early-read",key,src])
                    continue
            fields=self.schema.fields(row,self.sites) if self.schema else fields_in(row,self.sites)
            for k,v in fields:
                meta=shown.get(src)
                if k.startswith("D") and old.get(shell(k)) is not True:
                    self.violations.append(["early-read",k,src])
                    continue
                if (not meta or meta.get("epoch")!=self.epoch or meta.get("key")!=k or
                        not meta.get("sha256") or not 0<=meta.get("received",-1)<=received):
                    continue
                started=meta.get("camera_begin") if self.schema else meta["received"]
                if k.startswith("D") and (type(started) not in (int,float) or not isfinite(started)
                        or not 0<=started<=meta["received"]
                        or self.released.get(shell(k),inf)>(received if getattr(self.schema,"precollect",False) else started)):
                    self.violations.append(["unreleased-source",k,src])
                    continue
                if k in self.rows and self.rows[k]["facts"][self.name(k)]!=v:
                    self.conflict.add(k)
                    continue
                if k in self.conflict:
                    continue
                self.rows[k]=dict(object_id=k if self.schema else shell(k),facts={self.name(k):v},evidence_image_id=src)
                if k.startswith("S") and (self.schema.matches(v) if self.schema else v is True):
                    self.released.setdefault(k,received)
                accepted.append(k)
        if self.collective:
            # Commit atomically. An S in this answer cannot authorize another
            # field from the same request. A conflict invalidates the barrier.
            permitted=self.schema.released(self.sites,self.measurements)
            self.released={k:self.released.get(k,received) for k in permitted}
        return accepted


def distance(a,b):
    return dist([a[k] for k in "xyz"],[b[k] for k in "xyz"])


def resolve_station(value,goals):
    """Public goal vocabulary. A tolerance match must name exactly one pose."""
    if isinstance(value,str) and value in goals:
        return value
    if (isinstance(value,dict) and set(value)=={"x","y","z","yaw"}
            and all(type(v) in (float,int) and isfinite(v) for v in value.values())):
        matches=[k for k,p in goals.items()
                 if distance(p,value)<.06 and abs(p["yaw"]-value["yaw"])<.05]
        if len(matches)==1:
            return matches[0]
    return None


@dataclass(frozen=True)
class State:
    order: tuple
    facts: dict
    at: str
    age: float
    remaining: float
    # Excludes a request already in the air.
    sends: int
    images: int
    # The mobile experiment has no measured battery. Bound time in motion.
    motion_left: float
    shutter: bool = True
    verified_finish: bool = False
    # Existing conditional permission for a record-only reply at the *same*
    # newly confirmed bay. It grants no motion toward another cabinet.
    local_detail: bool = False
    # Set by the runtime only for a verified static offer. A fresh D retry
    # can then service the already released adjacent D on the way back.
    retry_window: bool = False
    retry_spent: bool = False
    # Possible final release sets, never current action permissions.
    collective_tails: tuple = ()

    def work(self):
        surveys=[k for k in self.order if k not in self.facts]
        owed=[detail(k) for k in reversed(self.order) if self.facts.get(k) is True and detail(k) not in self.facts]
        return surveys+owed


class Costs:
    """Interpolate neighboring measured legs and keep measured home legs separate."""
    def __init__(self,goals,history):
        self.goals=goals
        self.legs=[(r["meters"],r["seconds"]) for r in history["legs"] if not r["returning"]]
        self.home=[(r["meters"],r["seconds"]) for r in history["legs"] if r["returning"]]
        self.shots=list(history["photos"])
        self.feedback=[]
        self.prior=history
        self.cache={}
        self.read_cache={}
        self.initial_legs=len(self.legs)
        self.fresh_front=[]
        self.front_cache={}
        # Movement and evidence are separate. These measured clocks have
        # no conditions, target identities or service responses attached.
        self.calibration=history.get("role_legs",())
        self.role_minimum=history.get("role_minimum",4)
        self.previous_legs=[]
        self.role_centers={}
        self.nearest_history={}

    def update(self,a,b,seconds,photo=None):
        if a!=b and seconds>0:
            (self.home if b=="H" else self.legs).append((distance(self.goals[a],self.goals[b]),seconds))
            self.cache.clear()
            if self.calibration and isfinite(seconds):
                self.previous_legs.append((a[0]+b[0],distance(self.goals[a],self.goals[b]),seconds))
            if a.startswith("S") and b.startswith("S") and isfinite(seconds):
                self.fresh_front.append((distance(self.goals[a],self.goals[b]),seconds))
        if photo and photo>0:
            self.shots.append(photo)

    def role_prediction(self,a,b):
        """Learn equal-spans for each origin and destination skill.

        One robust center per past layout, not one vote per detector.
        Reject sparse transfers. Use the same three-observation prior
        strength and .03 m tolerance as the existing front timing update.
        """
        if not self.calibration or a==b:
            return None
        span=distance(self.goals[a],self.goals[b])
        pair=a[0]+b[0]
        key=pair,span
        if key not in self.role_centers:
            samples={}
            for r in self.calibration:
                if (r["roles"]==pair and abs(r["meters"]-span)<=.03 and isfinite(r["seconds"])
                        and r["seconds"]>0 and r["meters"]>0):
                    samples.setdefault(r["block"],[]).append(r["seconds"]+span-r["meters"])
            self.role_centers[key]=(median(median(v) for v in samples.values())
                                    if len(samples)>=max(4,self.role_minimum) else None)
        base=self.role_centers[key]
        if not base or base<=0:
            return None
        feedback=[t+span-l for p,l,t in self.previous_legs if p==pair and abs(span-l)<=.03]
        return max(0.,(3*base+sum(feedback))/(3+len(feedback)))

    def nearest_measured(self,home,span):
        """Stable nearest three for append-only flight measurements.

        A record outside the first three of the old prefix cannot enter
        the first three when we append more observations. Keep old ties
        in original order, ahead of any new measurements at equal range.
        Never share the price across skills or hot and cold home legs.
        """
        data=self.home if home else self.legs
        if not self.prior.get("rolling_neighbors"):
            return sorted(data,key=lambda pair:abs(span-pair[0]))[:3]
        key=home,span
        identity,prior,near=self.nearest_history.get(key,(None,0,()))
        if identity is not data or prior>len(data):
            prior=0
            near=()
        if prior!=len(data):
            near=tuple(sorted((*near,*data[prior:]),key=lambda pair:abs(span-pair[0]))[:3])
            self.nearest_history[key]=(data,len(data),near)
        return near

    def travel(self,a,b):
        if a==b:
            return 0.
        if (a,b) not in self.cache:
            if self.calibration:
                predicted=self.role_prediction(a,b)
                if predicted is not None:
                    self.cache[a,b]=predicted
                    return predicted
            meters=distance(self.goals[a],self.goals[b])
            # Median intercept after a unit-slope local distance correction.
            near=self.nearest_measured(b=="H",meters)
            price=max(0.,median(t+meters-d for d,t in near))
            if self.prior.get("leg_span") and "H" not in (a,b):
                # A distant recheck can require several stops. Price the
                # transfer as a sequence of calibrated, shorter legs.
                from math import ceil
                steps=max(1,ceil(meters/self.prior["leg_span"]))
                if steps>1:
                    piece=meters/steps
                    local=self.nearest_measured(False,piece)
                    price=max(price,steps*median(t+piece-d for d,t in local))
            self.cache[a,b]=price
        return self.cache[a,b]

    def front_duration(self,a,b,minimum):
        """Price a local survey leg using past measurements at the same span.

        Neighboring public poses may be reached with a few millimetres of
        variation. A nominal width tie must not give the oldest three
        measurements permanent precedence over all subsequent receipts.
        Keep the original fallback and the conservative feasibility bounds.
        """
        ordinary=self.travel(a,b)
        if (self.calibration and self.role_prediction(a,b) is not None
                and self.role_minimum>=minimum):
            return ordinary
        if (a==b or not a.startswith("S") or not b.startswith("S")):
            return ordinary
        length=distance(self.goals[a],self.goals[b])
        if not 0<length<=self.prior.get("leg_span",4.5):
            return ordinary
        key=length,minimum
        if key not in self.front_cache:
            nearby=[duration+length-span for span,duration in self.legs[:self.initial_legs]
                    if abs(span-length)<=.03 and isfinite(duration) and duration>0]
            self.front_cache[key]=median(nearby) if len(nearby)>=max(minimum,4) else None
        center=self.front_cache[key]
        if not center or center<=0:
            return ordinary
        recent=[t+length-d for d,t in self.fresh_front if abs(length-d)<=.03]
        # Same three-observation prior strength as the existing service
        # update. No future leg or action from another current arm enters.
        return (3*center+sum(recent))/(3+len(recent))

    def estimate(self,k,images):
        # One branch expansion prices the same skill many times. Feedback
        # is append-only, so a new receipt invalidates all earlier prices.
        tag=k[0],images,len(self.feedback)
        if tag in self.read_cache:
            return self.read_cache[tag]
        rows=[r["duration"] for r in self.prior["service"] if r["ok"] and r["n"]==images]
        if not rows:
            rows=[r["duration"] for r in self.prior["service"] if r["ok"]]
        live=[t for source,t in self.feedback if source.startswith(k[0])]
        self.read_cache[tag]=median(rows) if not live else (median(rows)*3+sum(live))/(3+len(live))
        return self.read_cache[tag]


def certificate(s, next_site, costs, options):
    """A common, deliberately conservative recourse schedule.

    After the irrevocable step, service any triggered work and return to
    its parent anchor before leaving the segment. Unreadable pictures get a
    reserved recapture and read. A service outage or repeated unreadability
    remains a failure, never a promised successful reply.
    """
    if s.collective_tails and not options.get("inbound_recourse"):
        return dict(ok=False,why="needs-complete-survey")
    if options.get("inbound_recourse"):
        from .inbound import capacity
        return capacity(s,next_site,options)
    remaining=s.work()
    if (not s.order or s.at not in remaining or next_site not in remaining or
            next_site==s.at or next_site=="H" or min(s.motion_left,s.sends,s.remaining)<0):
        return dict(ok=False,why="not-released")
    if not s.shutter:
        return dict(ok=False,why="source-unavailable")
    # A D slot can only appear through a returned positive in State.work().
    if next_site.startswith("D") and s.facts.get(shell(next_site)) is not True:
        return dict(ok=False,why="no-receipt")
    ask=options["service_bound"]
    photo=options["photo_bound"]
    verify=options["check_bound"]
    motion=options["move_bound"]
    ret=options["home_bound"]
    # A validated response may be used after the larger of travel and service.
    first=max(max(0.,ask-s.age),motion+photo)+verify
    prefix=Load(first,motion,0,exit=next_site)
    segments=[]
    location=next_site
    domains={}
    visible={}
    # A fixed affordable *fallback*, not the forecast of the greedy trajectory.
    # Come back from an early visit to inspect the prior bay if needed.
    for k in [s.at,next_site]+[j for j in remaining if j not in (s.at,next_site)]:
        if k!=s.at:
            move=0. if k==location else motion
            exposure=0. if k==next_site else photo
            segments.append(Segment("read-"+k,(),{():Load(move+exposure+ask+verify,move,1,exit=k)},
                                    entry=location,exit=k))
            location=k
        if k.startswith("S"):
            domains[k]=(False,True)
            # Causal by sequence. Its scene-independent lower release is zero.
            visible[k]=0.
            segments.append(Segment("if-positive-"+k,(k,),{
                (False,):Load(0.,exit=location),
                (True,):Load(2*motion+photo+ask+2*verify,2*motion,1,exit=location)},
                entry=location,exit=location))
    # Reserve a single global retry, including travel out and back, and a
    # controller round after the final return. Remaining uncertainty is charged
    # as a mission failure, not silently pruned as a low-probability fault.
    segments.append(Segment("recover",(),{():Load(2*motion+photo+ask+verify,2*motion,1,exit=location)},
                            entry=location,exit=location))
    segments.append(Segment("home-and-report",(),{():Load(ret+photo+ask+verify,ret,1,exit="H")},
                            entry=location,exit="H"))
    result=certify(tuple(segments),domains,visible,Limits(s.remaining,energy=s.motion_left,
                   sends=s.sends,origin=next_site,destination="H"),prefix=prefix,depth=2)
    return dict(ok=result.admitted,why=result.reason,
                seconds=result.bound if isfinite(result.bound) else None,
                sends=sum(max(load.sends for load in seg.cases.values()) for seg in segments),
                motion=motion+sum(max(load.energy for load in seg.cases.values()) for seg in segments),
                steps=[q.name for q in segments],open=list(domains))


def histories(s,costs,options):
    """No future latency. Use medium continuations, and separate max-era trigger sensitivity.

    Archived equipment positives were judged with a different effort. Neither
    their seconds nor their outcomes are paired with room latencies as if they
    were observed together. Stress positive/latency dependence in both directions.
    """
    past=costs.prior
    matched=[r for r in past["service"] if r["n"]==s.images and r["phase"]=="continuation"]
    if not matched or any(not r["ok"] for r in matched):
        return {}
    rows=[Sample(r["key"],r["block"],r["duration"],()) for r in matched]
    alive,unknown=survival(rows,s.age)
    if unknown or len(alive)<options["min_rows"]:
        return {}
    triggers=past["triggers"]
    positive=triggers["positive"]
    total=sum(triggers.values())
    if not total or not positive or not triggers["negative"]:
        return {}
    lo=positive/total
    hi=1-triggers["negative"]/total
    # Older missed replies expand a probability interval. The duration rank
    # used in sensitivity is a scenario, not a label for the current request.
    live=[(t,v) for k,t,v in past.get("row_returns",[]) if k==s.at[0] and t>s.age]
    rows_here=[r for r in past.get("mobile",[]) if r["role"]==s.at[0] and r["duration"]>s.age]
    if any(r["status"] not in ("complete","timeout","network_error") for r in rows_here):
        return {}
    # The first mobile scene confounds image count with position. Keep
    # the observed joint reply/clock as an additional role-level stress
    # only. Do not infer a site's label from the number of attachments.
    if rows_here:
        live=[(r["duration"],r["outcome"]) for r in rows_here if r["status"]=="complete"]
    groups=windows(alive,n=options["resamples"],minimum=options["min_rows"])
    if options.get("observed_speed"):
        times=[d for k,d in costs.feedback if k[0]==s.at[0]]
        if times:
            # Only earlier completed readings enter the clock update. A
            # change in current conditions creates an *extra* stress group.
            med=median(v["duration"] for v in matched)
            factor=(3*med+sum(times))/((3+len(times))*med)
            scaled=[Sample(r.key+"-local",r.block,r.duration*factor,()) for r in rows if r.duration*factor>s.age]
            if len(scaled)>=options["min_rows"]:
                groups["local-speed"]=scaled
    estimates={}
    # Bootstrap repeats must keep their multiplicity. Histories are
    # immutable, so a repeated draw can use its original weighted object.
    branches={}
    def branch(r,fault,weight):
        tag=(r.key,fault,weight)
        if tag not in branches:
            branches[tag]=Sample(r.key+str(fault),r.block,r.duration,(fault,),weight=weight)
        return branches[tag]
    for group,samples in groups.items():
        if not s.at.startswith("S"):
            estimates[group]=samples
            continue
        for name,prob in (("low",lo),("high",hi)):
            estimates[group+"-"+name]=[
                branch(r,fault,w)
                for r in samples for fault,w in ((True,prob),(False,1-prob)) if w>0]
    if s.at.startswith("S"):
        for label,direction in (("slow-positive",True),("fast-positive",False)):
            ordered=sorted(alive,key=lambda r:r.duration,reverse=direction)
            if options.get("fractional_mass"):
                # A split atom is required whenever p*n is not integral.
                # Rounding 73/143 upward in a group of four assigned 3/4
                # of its mass to positives and exceeded the stress bound.
                coupled=[]
                for i,r in enumerate(ordered):
                    fraction=min(1.,max(0.,hi*len(ordered)-i))
                    for v,weight in ((True,fraction),(False,1-fraction)):
                        if weight>0:
                            coupled.append(Sample(r.key+label+str(v),r.block,r.duration,(v,),weight=weight))
                estimates[label]=coupled
            else:
                estimates[label]=[Sample(r.key+label,r.block,r.duration,(i<hi*len(ordered),))
                                  for i,r in enumerate(ordered)]
    if len(live)>=options["min_rows"]:
        estimates["mobile-observed"]=[Sample("row"+str(i),"row",t,(v,)) for i,(t,v) in enumerate(live)]
    return estimates


def future(s,costs,target,mode,duration,positive,future_faults=(),options=None,*,photo=None):
    """Cost to delivery. All later reads are sequential in this local comparison.

    The next cabinet is obligatory. If the pending gate turns positive, recover
    now (backtrack) or serve the released close-up on the inbound sweep (defer).
    All later surveys, outstanding details and the home leg are charged.
    """
    options=options or {}
    if photo is None:
        photo=median(costs.shots)
    wait=max(0.,duration-s.age)
    todo=[k for k in s.work() if k!=s.at]
    debt=detail(s.at) if s.at.startswith("S") and positive else None
    late=mode=="defer"
    at=s.at
    t=wait
    motion=0.
    prepared=None
    if mode!="wait":
        move=costs.travel(at,target)
        motion+=move
        t=max(wait,move+photo)
        prepared=target
        at=target
    route=[]
    if debt and not late:
        route.append(debt)
    for k in todo:
        route.append(k)
        if k in future_faults:
            route.append(detail(k))
    if debt and late:
        if options.get("suffix_consistent"):
            # The just-released detail is newer than earlier deferred work.
            # Keep the committed visit first, then apply State.work's order.
            older={k for k in todo if k.startswith("D")}
            pos=next((i for i,k in enumerate(route) if i>0 and k in older),len(route))
            route.insert(pos,debt)
        else:
            route.append(debt)
    last_read=0.
    for k in route:
        step=costs.travel(at,k)
        motion+=step
        physical=step+(0 if k==prepared else photo)
        read=costs.estimate(k,s.images)
        t+=physical+read
        if options.get("overlap_known") and at.startswith("D") and last_read:
            # D's result is a reading, not the permission for the next job.
            # Credit overlap only for the already released portion of this suffix.
            t-=min(physical,max(0.,last_read-options["compute_ms"]/1000))
        last_read=read
        at=k
    t+=costs.travel(at,"H")
    if not s.verified_finish:
        t+=photo+costs.estimate("H",s.images)
    motion+=costs.travel(at,"H")
    return t,motion,route


def select(s,costs,options,method="flexed",*,can_defer=True):
    start=perf_counter()
    answer={"selected":"wait","why":"no-next-job","at":s.at,"age":s.age,
            "pending":s.work(),"unpaid_seconds":s.remaining,"can_defer":bool(can_defer)}
    def finish():
        answer["compute_s"]=perf_counter()-start
        if answer["compute_s"]>options["compute_ms"]/1000:
            answer.update(selected="wait",why="calculation-limit")
        return answer
    targets=[k for k in s.work() if k!=s.at]
    if not targets or s.at not in s.work() or method in ("common","without-early"):
        return finish()
    target=targets[0]
    proof=certificate(s,target,costs,options)
    answer.update(target=target,proof=proof)
    if not proof["ok"]:
        answer["why"]="joint-"+proof["why"]
        return finish()
    if method in ("prefetch","without-history"):
        action=("advance-survey" if s.collective_tails else
                "defer" if method=="without-history" and can_defer and s.at.startswith("S") else "backtrack")
        answer.update(selected=action,why="fixed-legal")
        return finish()
    if s.collective_tails:
        from .collective import choose_pending
        answer.update(choose_pending(s,target,costs,options,proof))
        return finish()
    groups=histories(s,costs,options)
    # Every candidate at this dispatch sees the same measured shutter
    # history. Recompute at the next decision, never inside the sample loop.
    photo=median(costs.shots)
    initial_physical=costs.travel(s.at,target)+photo
    modes=["backtrack"]
    if can_defer and s.at.startswith("S") and method!="without-defer":
        modes.append("defer")
    # Later unknown checks take both bounding routes. These are not known outcomes.
    tail=tuple(k for k in targets if k.startswith("S"))
    deltas={}
    base={}
    local=[v for v in costs.prior.get("mobile",[]) if v["role"]==s.at[0]
           and v["n"]==s.images and v["duration"]>s.age]
    # Timing out *this same already sent job* fails both policies. A timeout
    # is not a cheap usable reply, nor does it reveal any missing outcome.
    outage=max(costs.prior["entry_outage"],sum(v["status"] in ("timeout","network_error") for v in local)/max(1,len(local)))
    answer.update(mobile_timing_support=len(local),shared_failure_stress=outage)
    def price(mode,r):
        positive=bool(r.outcome and r.outcome[0])
        key=mode,positive
        if key not in deltas:
            # Compare the two policies on each *same* later realization. Keep
            # the worst conditional excess, not separate optimistic futures.
            dt=[]
            anchors=[]
            for truth in product((False,True),repeat=len(tail)):
                active=tuple(k for k,v in zip(tail,truth) if v)
                a=future(s,costs,target,"wait",s.age,positive,active,options,photo=photo)
                b=future(s,costs,target,mode,s.age,positive,active,options,photo=photo)
                anchors.append(a[0])
                dt.append((b[0]-a[0],max(a[0],b[0]),max(a[1],b[1])))
            base[positive]=max(anchors)
            deltas[key]=max(v[0] for v in dt),max(v[1] for v in dt),max(v[2] for v in dt)
        diff,slow,motion=deltas[key]
        remaining=r.duration-s.age
        if motion>=s.motion_left or slow+remaining>=s.remaining:
            return Price.unknown(s.remaining)
        # Normalize to the paired wait continuation. Its omitted common suffix
        # cancels only under the explicitly checked time and motion limits.
        overlap=0 if mode=="wait" else min(remaining,initial_physical)
        t=base[positive]+remaining+diff-overlap
        amount=(1-outage)*t+outage*s.remaining
        return Price(amount,amount,outage,outage)
    result=choose("wait",modes,groups,price,margin=options["margin"],max_risk=0.,
                  overhead=options["compute_ms"]/1000)
    answer.update(result)
    return finish()
