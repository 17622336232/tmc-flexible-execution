"""One conditional continuation over two complementary observations per location.

Plan and condition bits come from the user's controller and returned measurements.
No simulation truth, scenario label, future clock, or grade is an argument here.
"""
from dataclasses import dataclass
from itertools import product
from statistics import median
from time import perf_counter

from .dual_sensor import opposite
from .experience import Sample,Price,choose,windows,survival
from .mobile import distance
from .proof import Limits,Load,Segment,certify


@dataclass(frozen=True)
class Plan:
    order: tuple
    follow: tuple
    batch: bool
    combine_follow: bool
    advance: bool
    delay: bool
    finish: bool
    named: bool
    filters: tuple
    epoch: str
    collective: bool=False
    gated: bool=False
    priority: str=""
    follow_implicit: bool=False
    width_implicit: bool=False
    immediate_follow: str=""
    advisory_follow: bool=False
    split_at: int=0

    @property
    def follow_open(self):
        """Preserve the suggested order as incumbent, never as a new user ban."""
        return self.follow_implicit or self.advisory_follow and self.delay and self.advance and not self.named

    def __post_init__(self):
        if (type(self.split_at) is not int or self.split_at and (
                self.split_at not in (1,2,3) or self.batch or self.combine_follow
                or self.named or not self.finish or not self.advance or not self.delay
                or not self.width_implicit or len(self.order)!=4
                or set(self.order)!={"S1","S2","S3","S4"}
                or len(self.follow)!=4 or set(self.follow)!={"D1","D2","D3","D4"})):
            raise ValueError("Unavailable two-stage grouping")
        if self.immediate_follow and (self.immediate_follow not in self.follow or self.named or self.batch
                or self.collective or self.combine_follow or not self.delay or not self.advance):
            raise ValueError("Invalid conditional follow-up")
        if self.priority and (self.priority not in self.order or self.named or self.batch
                or self.collective or self.combine_follow or not self.delay or not self.advance):
            raise ValueError("Invalid local priority")

    def next(self,facts,delayed=False):
        """Choose only from the declared order given the *visible* prefix."""
        if self.priority and self.priority not in facts:
            return (self.priority,)
        # Changing the time of ONE locally approved follow-up never
        # releases its judgment or cancels an older obligation.
        if (self.immediate_follow and self.immediate_follow not in facts
                and facts.get(opposite(self.immediate_follow)) is True):
            return (self.immediate_follow,)
        if self.named:
            hit=next((k for k,v in facts.items() if k.startswith("S") and v),None)
            if hit:
                return () if opposite(hit) in facts else (opposite(hit),)
        pending=[k for k in self.order if k not in facts]
        due=[k for k in self.follow if k not in facts and facts.get(opposite(k)) is True]
        if pending:
            if due and not delayed and not self.collective:
                return tuple(due[:1])
            if self.split_at:
                # No entry is released by its forecast. Crossing this
                # boundary requires accepted measurements of the prefix.
                first=self.order[:self.split_at]
                return tuple(k for k in first if k not in facts) or tuple(pending)
            return tuple(pending if self.batch else pending[:1])
        return tuple(due if self.combine_follow else due[:1])

    def active_bits(self,facts):
        """Exhaustive outcomes needed for movement. Other bits change
        the report only. They never authorize skipping a missing source."""
        if self.named:
            fronts=[k for k in self.order+self.follow if k.startswith("S")]
            hit=next((k for k in fronts if facts.get(k) is True),None)
            for match in ([hit] if hit else [k for k in fronts if k not in facts]+[None]):
                yield {k:(k==match if k.startswith("S") else True) for k in self.order+self.follow}
            return
        if self.collective and not set(self.order)<=set(facts):
            # Every nonempty subset including ties can require a visit.
            # Earlier "not released yet" values carry no negative evidence.
            for bits in product((True,False),repeat=len(self.order)):
                if any(bits):
                    yield dict(zip(self.order,bits))
            return
        absent=[k for k in self.order if k not in facts]
        for bits in product((True,False),repeat=len(absent)):
            yield dict(facts,**dict(zip(absent,bits)))

    def route(self,facts,values,delayed):
        """A test witness. Never expose the simulated route to execution."""
        seen=dict(facts)
        batches=[]
        for _ in range(9):
            group=self.next(seen,delayed)
            if not group:
                return tuple(batches)
            if set(group)&set(seen):
                raise ValueError("Repeated material")
            batches.append(group)
            seen.update({k:values.get(k,True) for k in group})
            if self.collective and set(self.order)<=set(seen):
                seen.update({k:values[k] for k in self.order})
        raise ValueError("Continuation does not terminate")


def authorize(robot,reply):
    """Resolve roles by the public camera vocabulary, not by task family."""
    if not isinstance(reply,dict):
        return None
    work=reply.get("work")
    move=reply.get("action")
    book=robot.ledger
    if (not isinstance(work,dict) or not isinstance(move,dict) or move.get("type")!="move"
            or move.get("immediate",False) is not False or work.get("finish")!="H"
            or reply.get("report") is not None or reply.get("records") or book.rows
            or not robot.fresh() or book.conflict or book.violations
            or robot.scene["catalog"]["scene_conditions"].get("dynamic") is not False):
        return None
    first,second=work.get("sweep"),work.get("after_survey")
    a=set(book.sites)
    if (any(type(lst) is not list or len(lst)!=4 or any(type(k) is not str for k in lst)
            or len(set(lst))!=4 for lst in (first,second))
            or set(first) not in (a,{opposite(k) for k in a}) or set(second)!={opposite(k) for k in first}
            or robot.resolve(move.get("goal"))!=first[0] or work.get("on_read") not in ("each","together")):
        return None
    group=work.get("on_survey")=="group"
    batch=work["on_read"]=="together"
    if batch and not group:
        return None
    hint=work.get("keep_if")
    hints=tuple((k,v) for k,v in hint.items() if k in book.schema.properties and type(v) is bool
                ) if type(hint) is dict else ()
    return Plan(tuple(first),tuple(second),batch,group and work.get("on_follow")=="together",
                work.get("on_pair_leg")=="released_leg",work.get("on_owed")=="on_return",
                work.get("on_finish")=="return_verified",bool(book.schema.single_target),hints,robot.epoch)


def steps(goals,a,b):
    # via_observed can use each previously visited S pose only once,
    # and each must decrease distance by >.5 m. Include both endpoint
    # tolerances. This bound does not assume the next pose is observed.
    if a==b:
        return 0
    return 1+sum(k not in (a,b) and k.startswith("S")
                 and distance(p,goals[b])+.5<=distance(goals[a],goals[b])+.21
                 for k,p in goals.items())


@dataclass(frozen=True)
class Window:
    at: str
    seconds: float
    motion: float
    sends: int
    pending: bool=False
    repair_available: bool=True


def certificate(plan,facts,delayed,frame,goals,options,*,advance=None):
    """Max over outcomes of the SAME causal program, including missed
    observation, restoration, one repair, one handback and home reserve.
    Do not expose an unknown result as a key visible before dispatch.
    """
    m,p,s,h,c=[options[k+"_bound"] for k in ("move","photo","service","home","check")]
    routes=set()
    for outcome in plan.active_bits(facts):
        tour=plan.route(facts,outcome,delayed)
        if not tour or frame.at!=tour[0][-1 if frame.pending else 0]:
            return {"ok":False,"reason":"pose-or-work"}
        routes.add(tour)
    loads=[]
    extra=1+steps(goals,advance,frame.at) if advance else 0
    legs={}
    for tour in routes:
        future=[k for batch in (tour[1:] if frame.pending else tour) for k in batch]
        moves=extra
        for edge in zip([frame.at]+future,future):
            if edge not in legs:
                legs[edge]=steps(goals,*edge)
            moves+=legs[edge]
        # A single lost answer may involve four already captured sources.
        # Restore first, retain all those sources and reserve one retry.
        reserve=1+int(frame.repair_available)
        sends=len(tour)+reserve
        photos=len(future)+int(advance is not None)+reserve
        motion=moves*m+h
        seconds=motion+sends*s+photos*p+(moves+2*sends+photos)*c
        loads.append(Load(seconds,motion,sends))
    worst=Load(max(r.seconds for r in loads),max(r.energy for r in loads),max(r.sends for r in loads))
    proof=certify((Segment("same-physical-endpoint",(),{():worst}),),{}, {},
                  Limits(frame.seconds,frame.motion,frame.sends))
    return dict(ok=proof.admitted,reason=proof.reason,paths=len(routes),sends=worst.sends,
                seconds=worst.seconds,motion=worst.energy,extra_steps=extra)


def history(rows,field,width,age,options):
    support=[Sample(str(i),r["block"],r["duration"],tuple(r["outcome"]),r["status"])
             for i,r in enumerate(rows) if r["field"]==field and r["n"]==width]
    live,unknown=survival(support,age)
    blocks=len({r.block for r in live})
    minimum=options["min_rows"]
    groups=windows(live,n=options["resamples"],minimum=minimum) if blocks>=minimum and not unknown else {}
    return groups,blocks,len(live)

DETAIL_CLOCKS=("asset_id","extinguisher_present")


def next_is_fixed(plan,facts,group,later):
    """For an already due single follow-up, ignore *all* outcome values.

    Sharing a service clock cannot release any work, predict the current
    answer, modify a route or suggest extra visits. A missing response
    remains a loss or recovery case in the comparison.
    """
    if (not plan.gated or plan.named or len(group)!=1 or group[0] not in plan.follow
            or facts.get(opposite(group[0])) is not True):
        return None
    successors=set()
    for bits in plan.active_bits(facts):
        route=plan.route(facts,bits,later)
        if len(route)<2 or route[0]!=group:
            return None
        successors.add(route[1][0])
    if len(successors)!=1:
        return None
    site,=successors
    if site in plan.follow and facts.get(opposite(site)) is not True:
        return None
    return site


def fixed_clock(rows,field,age,options):
    # Never borrow the meaning, prevalence or identity of another field.
    # Preserve layout clustering, elapsed time and failed service returns.
    compact=[dict(block=r["block"],n=1,duration=r["duration"],outcome=(),
                  status=r["status"],field="follow-time")
             for r in rows if r["field"] in DETAIL_CLOCKS and r["n"]==1]
    exact=[r for r in rows if r["field"]==field and r["n"]==1 and r["duration"]>age]
    if not any(r["status"]=="complete" for r in exact):
        return {},0,0
    groups,blocks,n=history(compact,"follow-time",1,age,options)
    # Protect the sparse matching sample separately. It need not cover
    # four layouts on its own, but it still has to support the decision.
    if groups:
        groups["same-observation"]=[Sample("same-"+str(i),r["block"],r["duration"],(),r["status"])
                                    for i,r in enumerate(exact)]
    return groups,blocks,n


def decide(plan,facts,delayed,frame,schema,costs,options,age):
    """Price an early leg against waiting at the same decision.

    Compare identical remaining jobs, camera types and terminal poses on
    every possible future. Cancel only identical service and shutter costs.
    If the tentative photo is not needed next, charge both the wasted leg
    and a return to the exact original pose. Never pick an action based on
    which unseen branch will occur. Failure pays the horizon on both sides.
    """
    start=perf_counter()
    group=plan.next(facts,delayed)
    result=dict(selected="wait",at=frame.at,age_s=age,views=list(group),proof={"ok":False})
    def done(why):
        result.update(why=why,compute_s=perf_counter()-start)
        if result["compute_s"]>options["compute_ms"]/1000.:
            result.update(selected="wait",why="calculation-limit")
        return result
    if not group or not plan.advance or not frame.pending or group[-1]!=frame.at:
        return done("no-pending-grant")
    if plan.gated:
        field=schema.name(group[0])
    elif group[0].startswith("D"):
        field="extinguisher_present"
    elif "blocked" in schema.properties and not plan.named:
        field="blocked"
    else:
        return done("no-matching-field")
    groups,blocks,n=history(costs.prior.get("two_views",[]),field,len(group),age,options)
    result.update(blocks=blocks,support=n,field=field)
    fixed=None
    if not groups and options.get("fixed_follow_clock") is True and field in DETAIL_CLOCKS:
        fixed=next_is_fixed(plan,facts,group,delayed)
        if fixed:
            groups,blocks,n=fixed_clock(costs.prior.get("two_views",()),field,age,options)
            result.update(blocks=blocks,support=n,fixed_successor=fixed)
    if not groups:
        return done("no-history-support")
    hint=dict(plan.filters).get(field)
    # Compare all futures, not just outcomes in the clock sample. Only
    # current observation signs can be associated with that sample.
    worlds=tuple(plan.active_bits(facts))
    plans={}
    def future(bits,later):
        tour=plan.route(facts,bits,later)
        if tour[0]!=group:
            raise ValueError("Unreleased reordering")
        rest=tour[1:]
        keys=[k for part in rest for k in part]
        price=sum(costs.travel(a,b) for a,b in zip([frame.at]+keys,keys+["H"]))
        return keys[:1],sorted(rest),price
    incumbent=[future(bits,delayed) for bits in worlds]
    alternatives={}
    # A delayed second observation cannot accidentally create a different
    # read width. No extrapolation between unlike model services.
    can_delay=(not delayed and plan.delay and not plan.named and not plan.batch
               and not plan.combine_follow and group[0] in plan.order)
    for later in ((delayed,True) if can_delay and not plan.collective else (delayed,)):
        scenario=[future(bits,later) for bits in worlds]
        if any(a[1]!=b[1] for a,b in zip(incumbent,scenario)):
            continue
        proposals=sorted({next_[0] for next_,_,_ in scenario if next_})
        for site in proposals:
            if fixed and (site!=fixed or later!=delayed):
                continue
            if plan.gated and site in plan.follow and facts.get(opposite(site)) is not True:
                continue  # no pending observation can authorize its own approach
            key=("delay:" if later and not delayed else "move:")+site
            witness=certificate(plan,facts,later,frame,costs.goals,options,advance=site)
            if witness["ok"]:
                alternatives[key]=(site,later,witness)
                plans[key]=scenario
    if not alternatives:
        return done("no-joint-continuation")
    shot=median(costs.shots)
    # Shift all samples by the same constant so Price can represent
    # signed path differences without changing any paired gain.
    def evaluate(mode,sample):
        if sample.status not in ("complete","unresolved"):
            return Price(frame.seconds,frame.seconds,1.,1.)
        anchor=frame.seconds
        if mode=="wait":
            return Price(anchor,anchor)
        dest=alternatives[mode][0]
        forward=costs.travel(frame.at,dest)+shot
        back=costs.travel(dest,frame.at)
        uncovered=max(0.,forward-max(0.,sample.duration-age))
        if sample.status!="complete":
            return Price(anchor+uncovered+back,anchor+uncovered+back)
        gains=[]
        for ix,bits in enumerate(worlds):
            if plan.gated and not plan.collective and group[0] in plan.order:
                if tuple(bits[k] for k in group)!=tuple(schema.matches(v) for v in sample.outcome):
                    continue
            if hint is not None and field in getattr(schema,"properties",()) and group[0] in plan.order and not plan.named:
                if tuple(bits[k] for k in group)!=tuple(v is hint for v in sample.outcome):
                    continue
            next_,_,cost=plans[mode][ix]
            delta=incumbent[ix][2]-cost
            gains.append(delta+(forward-uncovered if next_==[dest] else -uncovered-back))
        worst=min(gains) if gains else -uncovered-back
        return Price(max(0.,anchor-worst),max(0.,anchor-worst))
    vote=choose("wait",sorted(alternatives),groups,evaluate,margin=options["margin"],
                overhead=options["compute_ms"]/1000.)
    result.update(scores=vote["scores"],alternatives=list(alternatives))
    if vote["selected"]!="wait":
        target,later,proof=alternatives[vote["selected"]]
        result.update(target=target,delayed=later,proof=proof,selected=vote["selected"])
    return done(vote["why"])

def service_after_write(series,field,block,job,envelope):
    """Bind the entire historical primary clock, including its local send.

    Never align readings by position alone. A repeated duration with an
    ambiguous phase, or an absent matched entry, cannot justify a switch.
    Terminal failures are tested before this price is considered.
    """
    from .conditional_choice import post_write
    index={}
    for r in series:
        if r["field"]==field and r["block"]==block and r["status"]=="complete":
            key=r["n"],r["duration"]
            index.setdefault(key,[]).append(r)
    def remaining(width,seconds,outcome=None):
        rows=index.get((width,seconds),[])
        if len(rows)!=1 or (outcome is not None and rows[0]["outcome"]!=[outcome]):
            return None
        return post_write(rows[0])
    if job=="together":
        values=[remaining(len(envelope["outcome"]),envelope["group"])]
    else:
        values=[remaining(1,t,v) for t,v in zip(envelope["single"],envelope["outcome"])]
    return values if values and all(v is not None for v in values) else None


def follow_upper_windows(series,plan,schema):
    """Upper credit from *observed* residual windows of the same follow-up.

    The primary trials never supply a detail clock. A layout, role or
    width with no matching detail, a missing write, or a failed detail
    keeps the older, maximally favorable credit for the incumbent.
    This empirical limit is used only to price alternatives. It is not a
    hard duration bound, answer, or basis for access to the second view.
    """
    from .conditional_choice import role,post_write
    field=role(plan,schema,(plan.follow[0],))
    caps={}
    for row in series:
        if row["field"]!=field:
            continue
        key=row["block"],row["n"]
        window=post_write(row) if row["status"]=="complete" else None
        if window is None:
            caps[key]=float("inf")
        else:
            caps[key]=max(caps.get(key,0.),window)
    return caps


def first_batch(plan,frame,schema,costs,options,scope,*,delayed=False):
    """One proposed reading schedule versus the other feasible reading order.

    Match requests within a historical layout. Give the incumbent its best
    possible leg overlap, price the alternative without overlap, and retain
    the incumbent on an ambiguous answer, changed follow-up job or short
    support. No request is issued in this comparison.
    """
    if (options.get("phase_pricing") and plan.batch and options.get("two_way_width")
            and options.get("program_calendar")):
        from .panel_timing import separate
        return separate(plan,frame,schema,costs,options,scope)
    if options.get("phase_pricing") and not plan.batch:
        from .panel_timing import assess
        return assess(plan,frame,schema,costs,options,scope,delayed=delayed)
    from dataclasses import replace
    from itertools import permutations
    start=perf_counter()
    incumbent="together" if plan.batch else "each"
    other="each" if plan.batch else "together"
    answer=dict(selected=incumbent,preferred=incumbent,changed=False)
    def finish(why):
        answer.update(why=why,compute_s=perf_counter()-start)
        if answer["compute_s"]>options["compute_ms"]/1000.:
            answer.update(why="calculation-limit",selected=incumbent,changed=False)
        return answer
    if (not scope.combine or plan.named or not plan.order[0].startswith("S")
            or not plan.delay and not plan.collective):
        return finish("unchanged-primary-order")
    field=schema.first if plan.gated else "blocked"
    if not plan.gated and field not in schema.properties:
        return finish("no-matching-field")
    rows=[r for r in costs.prior.get("series",()) if r["field"]==field]
    blocks=len({r["block"] for r in rows})
    answer["blocks"]=blocks
    if blocks<options["min_rows"] or not costs.shots:
        return finish("unmatched-widths")
    if options.get("material_schedule"):
        from .conditional_choice import width_risk
        risk=width_risk(rows,frame,incumbent,options)
        answer.update(service_risk=risk)
        if risk["risk_delta"]>0:
            return finish("increased-occupancy-or-failure-risk")
    if any(r["incomplete"] or not r["envelopes"] or not all(
            e["matching"] for e in r["envelopes"]) for r in rows):
        return finish("unresolved-series")
    if not plan.gated and field not in dict(plan.filters):
        return finish("no-release-estimate")
    alt=replace(plan,batch=not plan.batch)
    proof=certificate(alt,{},False,frame,costs.goals,options)
    answer.update(proof=proof)
    if not proof["ok"]:
        return finish("joint-limit")
    written=options.get("match_batch_writes") and options.get("require_write")
    if written:
        # A change of service shape must admit the full reserved program,
        # including every compatible follow-up, common recovery and home.
        from .conditional_choice import reserve
        available={alt.route({},world,False) for world in alt.active_bits({})}
        checked=reserve(available,frame,costs.goals,options,until=start+options["compute_ms"]*.001)
        answer.update(proof=checked,credit_origin="local-write")
        if not checked["ok"]:
            return finish("joint-limit")
    # For a missing order preference the same return-sweep option
    # belongs to the grouped policy. Certify one fixed sequence now.
    reverse=None
    if (written and options.get("return_sweep") and plan.follow_open and alt.batch
            and plan.delay and not plan.combine_follow and not options.get("disable_defer")):
        tail=tuple(opposite(k) for k in reversed(plan.order))
        if tail!=plan.follow and set(tail)==set(plan.follow):
            variant=replace(alt,follow=tail)
            tours={variant.route({},w,False) for w in variant.active_bits({})}
            extra=reserve(tours,frame,costs.goals,options,until=start+options["compute_ms"]*.001)
            answer["return_proof"]=extra
            if extra["ok"]:
                reverse=variant
    limit_follow=bool(written and options.get("match_follow_writes") and plan.follow)
    caps=(follow_upper_windows(costs.prior.get("two_views",()),plan,schema) if limit_follow else {})
    capped=set()
    missing=set()
    shot=median(costs.shots)
    def path(schedule,witness):
        route=schedule.route({},witness,False)
        tail=tuple(sorted(g for g in route if g[0] in schedule.follow))
        here=frame.at
        body=0.
        potential=[]
        for i,group in enumerate(route):
            for position in group:
                body+=costs.travel(here,position)+shot
                here=position
            if i+1<len(route):
                advance=costs.travel(here,route[i+1][0])+shot
                primary=group[0] in schedule.order
                if (written and primary and schedule.gated and route[i+1][0] in schedule.follow
                        and not getattr(schema,"precollect",False)):
                    # A still-pending primary or all-row barrier cannot
                    # authorize a physically gated secondary visit.
                    advance=0.
                potential.append((primary,advance,len(group)))
        return tail,body+costs.travel(here,"H"),potential
    samples=[]
    cache={}
    for row in rows:
        for j,e in enumerate(row["envelopes"]):
            service={"each":list(e["single"]),"together":[e["group"]]}
            if (any(not 0<t<=options["service_bound"] for prices in service.values() for t in prices)
                    or len(e["single"])!=len(plan.order) or len(e["outcome"])!=len(plan.order)):
                return finish("clock-range")
            if plan.gated:
                marks=schema.released(plan.order,dict(zip(plan.order,e["outcome"])))
                outcomes=tuple(k in marks for k in plan.order)
            else:
                outcomes=tuple(v is dict(plan.filters)[field] for v in e["outcome"])
            # Population counts, never historical locations. Bound every
            # arrangement of the same count using the planned coordinates.
            gains=[]
            returning=[]
            # Transport time belongs to a specific observed answer. Never
            # permute its release bit independently of that service clock.
            credited=service[incumbent]
            if written:
                credited=service_after_write(costs.prior.get("two_views",()),field,row["block"],incumbent,e)
                other_windows=service_after_write(costs.prior.get("two_views",()),field,row["block"],other,e)
                if not credited or not other_windows:
                    return finish("missing-width-submission")
            # Only the credited window may shrink. All setup and service
            # time is still charged to both complete-task calendars.
            bundles=tuple(zip(outcomes,credited if incumbent=="each" else e["single"]))
            for permutation in sorted(set(permutations(bundles))):
                outcome,aligned=zip(*permutation)
                if outcome not in cache:
                    witness=dict(zip(plan.order,outcome))
                    cache[outcome]=(path(plan,witness),path(alt,witness),
                                    path(reverse,witness) if reverse else None)
                cur,new,back=cache[outcome]
                if cur[0]!=new[0] or back and cur[0]!=back[0]:
                    return finish("different-secondary-requests")
                available=iter(aligned if incumbent=="each" else credited)
                overlap=0.
                if scope.parallel:
                    for primary,leg,width in cur[2]:
                        if primary:
                            window=next(available)
                        else:
                            key=row["block"],width
                            window=caps.get(key,float("inf"))
                            if limit_follow:
                                if window==float("inf"):
                                    missing.add(key)
                                elif window<leg:
                                    capped.add(key)
                        overlap+=min(window,leg)
                gains.append(cur[1]+sum(service[incumbent])-overlap-new[1]-sum(service[other]))
                if back:
                    returning.append(cur[1]+sum(service[incumbent])-overlap-back[1]-sum(service[other]))
            samples.append(Sample("%s-%d"%(row["block"],j),row["block"],max(e["group"],sum(e["single"])),
                                  (min(gains),min(returning) if returning else min(gains)),
                                  weight=1./len(row["envelopes"])))
    if limit_follow:
        answer.update(matched_detail_caps=len(capped),unknown_detail_caps=len(missing))
    groups=windows(samples,n=options["resamples"],minimum=options["min_rows"])
    def price(mode,sample):
        # All alternatives use one common reference in each history cell.
        base=max(abs(x) for x in sample.outcome)
        gain=0. if mode==incumbent else sample.outcome[int(mode=="together-return")]
        return Price(base-gain,base-gain)
    choices=[other]+(["together-return"] if reverse else [])
    vote=choose(incumbent,choices,groups,price,margin=options["margin"],
                overhead=options["compute_ms"]/1000.)
    name=vote["selected"]
    if name=="together-return":
        name="together"
        answer.update(return_order=reverse.follow,proof=answer["return_proof"])
    answer.update(selected=name,changed=name!=incumbent,scores=vote["scores"])
    return finish(vote["why"])
