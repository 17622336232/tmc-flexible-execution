"""V8 §§IV–V. Prefixes on a live observation, with an explicit conditional suffix.

All arguments are public, already observed, or frozen before the task. Hard
permissions and resource checks do not depend on frequency of a branch.
No forecast determines whether a condition is actually satisfied.
"""
from dataclasses import dataclass,replace
from itertools import combinations
from statistics import median
from time import perf_counter
from math import isfinite

from .dual_sensor import opposite
from .experience import Sample,Price,survival,windows
from .paired_choice import steps
from .proof import Limits,Load,Segment,certify
from .pending_slot import PendingSlot


@dataclass(frozen=True)
class Prefix:
    mode: str
    visits: tuple=()
    later: bool=False
    follow: tuple=()
    released_first: bool=False

    @property
    def label(self):
        return self.mode+("-defer" if self.later else "")+("-known" if self.released_first else "-return" if self.follow else "")


@dataclass(frozen=True)
class SurveyVisit(Prefix):
    """Distinct proof and price per optional source on a pending survey."""
    @property
    def label(self):
        return super().label+"-"+self.visits[0]


def reserve(tours,frame,goals,opt,program=Prefix("W"),stored=(),*,historical=False,
            until=float("inf"),legs=None,restore_at=None,approach_first=False):
    """Prove one causal program, independent of how rare a continuation is.

    frame.sends is the real balance just BEFORE dispatch. The same running
    service has one slot here and zero additional dispatches at launch.
    The camera may stop at every leg boundary. A missing or conflicting
    answer can force a physical return before controller handback.
    """
    legs={} if legs is None else legs
    def edge(a,b):
        if (a,b) not in legs:
            legs[a,b]=steps(goals,a,b)
        return legs[a,b]
    if (approach_first and frame.pending or historical and frame.pending and program.visits and restore_at is None
            or restore_at is not None and (not frame.pending or not historical or restore_at not in goals)
            or not tours or not all(tours) or (not frame.pending and program.visits)
            or frame.seconds<=0. or frame.motion<=0. or frame.sends<=0):
        return dict(ok=False,reason="pose-or-work")
    m,p,s,h,c=[opt[k+"_bound"] for k in ("move","photo","service","home","check")]
    spare=1+int(frame.repair_available)
    peak=[0.,0.,0]
    interruptions=0
    rescue=0.
    branches=0
    expiry=opt.get("cover_custody_loss") or opt.get("keep_single")
    slot=opt.get("_pending_slot")
    bounded=type(slot) is PendingSlot and slot.eligible(opt,program,frame,stored,historical)
    def charge(body,shots,calls,covered=0.):
        work=body*m+shots*p+s*calls+c*(body+shots+2*calls+1)-covered
        peak[0]=max(peak[0],work)
        peak[1]=max(peak[1],body*m)
        peak[2]=max(peak[2],calls)
    for route in tours:
        origin=route[0][-1 if frame.pending else 0]
        if not historical and not stored and not approach_first and origin!=frame.at:
            return dict(ok=False,reason="pose-or-work")
        for length in range(len(program.visits)+1):
            if perf_counter()>=until:
                return dict(ok=False,reason="calculation-limit")
            prefix=program.visits[:length]
            pose=prefix[-1] if prefix else frame.at
            moved=length if bounded else sum(edge(a,b) if i else 1 for i,(a,b) in enumerate(
                zip((frame.at,)+prefix,prefix)))
            # A second departure is allowed only after the first leg and
            # shutter finish AND before the original absolute service cap.
            # The first pair is inside that one reservation, even if the
            # second move crosses the observable reply. Retain both energy
            # charges, every check and the full final move and shutter.
            covered=m+p if bounded and length==2 and slot.bounds.overlap else 0.
            # On failure of both original and clarification, the ordinary
            # receiver can restore to the real point of dispatch. A previous
            # local shutter is already paid when the second leg is priced.
            if frame.pending and (not historical or restore_at is not None):
                # A remote read may have been submitted nowhere near its
                # original viewpoint. A failed delegation restores to the
                # point of dispatch, including after a second-leg quote.
                back=moved+edge(pose,restore_at if restore_at is not None else origin)
                rescue=max(rescue,back*m+h)
                charge(back,length+spare,1+spare,covered)
            # Only the already acquired local source can be spent as a
            # credit away from its station. An interrupted shutter earns
            # nothing. For a group prove the re-acquisition route too.
            rest=route[1:] if frame.pending else route
            availables=set(stored)
            if rest and len(rest[0])==1 and rest[0][0] in prefix[:-1]:
                availables.add(rest[0][0])
            # A copy can be invalidated before the authorized question.
            # Reacquiring one image changes the pose at the next duty.
            # Neither total loss nor perfect retention necessarily gives
            # the longest suffix. Cover all distinct remaining subsets.
            supplies=(availables,)
            if expiry and availables:
                used=tuple(sorted({part[0] for part in rest
                                   if len(part)==1 and part[0] in availables}))
                supplies=(subset for count in range(len(used)+1)
                          for subset in combinations(used,count))
            for stock in supplies:
                if expiry and availables and perf_counter()>=until:
                    return dict(ok=False,reason="calculation-limit")
                body=moved
                photos=length
                at=pose
                for group in rest:
                    for k in group:
                        if k in stock and len(group)==1:
                            continue
                        body+=edge(at,k)
                        at=k
                        photos+=1
                charge(body,photos+spare,len(route)+spare,covered)
                branches+=1
            interruptions+=1
    # All dependencies inside the segment use Plan.next on actual facts.
    # Collapse to a componentwise worst case at the common return interface.
    # No hidden outcome key is asserted to be visible before a receipt.
    elapsed,motion,calls=peak
    committed=Load(s,sends=1) if frame.pending else Load(0.)
    rest=Load(elapsed-committed.seconds,motion,calls-committed.sends,exit="home-ready")
    safe=certify((Segment("conditional-work",(),{():rest},exit="home-ready",return_energy=h),
                  Segment("return-and-submit",(),{():Load(h+c,h,exit="H")},
                          entry="home-ready",exit="H")),{}, {},
                 Limits(frame.seconds,frame.motion,frame.sends,destination="H"),
                 prefix=committed,until=until)
    extra={"custody_branches":branches} if expiry else {}
    if bounded:
        extra.update(slot_until=slot.deadline,atomic_visits=2,
                     before_departure_s=m+p if slot.bounds.overlap else 0.)
    return dict(ok=safe.admitted,reason=safe.reason,paths=len(tours),interruptions=interruptions,
                seconds=elapsed+h+c,motion=motion+h,sends=calls,clarification=frame.repair_available,
                recovery_motion=rescue,**extra)


def role(plan,schema,group):
    if len({k[:1] for k in group})>1:
        # Mixed questions are independent instruments. Never transfer a
        # four-front latency or release distribution into S,S,S,D.
        return ("mixed",tuple(schema.name(k) for k in group))
    if plan.gated:
        return schema.name(group[0])
    if group[0].startswith("S"):
        return "identity_match" if plan.named else "blocked"
    return "extinguisher_present"


def post_write(row):
    at=row.get("write_s")
    if type(at) not in (int,float) or not 0<=at<=row["duration"]:
        return None
    return row["duration"]-at


def reservation_basis(rows,field,width,opt):
    """Choose one age origin before seeing the in-flight outcome.

    The older instrument measured reservation and completion for all
    questions but submission for only a few groups. Condition directly
    on total elapsed time instead of fabricating a per-request upload.
    This coarser distribution cannot authorize movement on its own.
    """
    if not opt.get("use_older_clocks") or not opt.get("require_write"):
        return False
    matching=[v for v in rows if v["field"]==field and v["n"]==width]
    exact={v["block"] for v in matching if post_write(v) is not None}
    return (len(exact)<opt["min_rows"] and len({v["block"] for v in matching})>=opt["min_rows"]
            and any(v["status"]=="complete" and v.get("write_s") is None for v in matching))


def balance_layouts(samples):
    """One unit of mass per eligible layout, *before* conditioning on age.

    Another controller reading the same scene is not a new layout. Preserve
    the row, sign, failure and exact duration of every observation. Retain
    its original share if another request on the layout has already ended.
    """
    from collections import Counter
    size=Counter(v.block for v in samples)
    return [replace(v,weight=v.weight/size[v.block]) for v in samples]


def support(plan,facts,group,field,history,age,opt):
    """Joint outcomes and actual elapsed survival at the observable search stage."""
    rank=1+sum(k.startswith("S") for k in facts) if field=="identity_match" else 0
    if opt.get("current_samples") is not None:
        from .recent_pace import quantile
        samples=opt["current_samples"]
        live,unknown=survival(samples,age)
        count=len({v.block for v in live if v.status=="complete"})
        groups=windows(live,n=opt["resamples"],minimum=opt["min_rows"]) if (
                        not unknown and count>=opt["min_rows"]) else {}
        return groups,dict(field=field,rank=rank,support=len(live),blocks=count,
                    age_from="local-write",censored=len(unknown),pivot=quantile(samples,.5),
                    time_factor=opt["time_factor"],prior_primary=opt["prior_primary"],
                    cutoff=opt["local_cutoff"])
    # Conditional on an observed local write, connection failures are
    # impossible for this live question. Keep them in all future costs
    # and in the end-to-end score. Never subtract a population average
    # from a different record or discard a post-submission timeout.
    written=opt.get("require_write",False) and not reservation_basis(history,field,len(group),opt)
    samples=[]
    compact=opt.get("compact_balance") and opt.get("balance_layouts")
    if compact:
        from collections import Counter
        blocks=Counter()
    for i,v in enumerate(history):
        if v["n"]!=len(group) or v["field"]!=field or rank and v.get("rank")!=rank:
            continue
        seconds=post_write(v) if written else v["duration"]
        if seconds is not None:
            args=(str(i),v["block"],seconds,tuple(v["outcome"]),
                           "censored" if v["status"]=="timeout" else v["status"])
            if compact:
                blocks[v["block"]]+=1
                samples.append(args)
            else:
                samples.append(Sample(*args))
    if compact:
        samples=[Sample(*v,weight=1./blocks[v[1]]) for v in samples]
    elif opt.get("balance_layouts"):
        samples=balance_layouts(samples)
    active,unknown=survival(samples,age)
    count=len({v.block for v in active})
    groups=windows(active,n=opt["resamples"],minimum=opt["min_rows"]) if (
        count>=opt["min_rows"] and not unknown and any(r.status=="complete" for r in active)) else {}
    return groups,dict(field=field,rank=rank,support=len(active),blocks=count,
                      age_from="local-write" if written else "reservation",
                      censored=len(unknown),pivot=median([v.duration for v in samples]) if samples else None)


def project(plan,schema,group,field,sample):
    """Predict only the dependency that the current observed field can release."""
    if sample.status!="complete" or plan.collective or len(group)!=len(sample.outcome):
        return None
    if field=="identity_match":
        return sample.outcome if all(type(v) is bool for v in sample.outcome) else None
    if group[0] not in plan.order:
        return None
    if plan.gated:
        if not all(schema.valid(schema.first,v) for v in sample.outcome):
            return None
        return tuple(schema.matches(v) for v in sample.outcome)
    hint=dict(plan.filters).get(field)
    if hint is not None and field in schema.properties:
        return tuple(v is hint for v in sample.outcome)
    # No prediction by negating a missing hint.
    return None



def panel_parameters(counts,width):
    """Exchangeable within-row correlation, estimated on completed *old* panels."""
    mean=sum(counts)/(width*len(counts))
    cross=sum(t*(t-1) for t in counts)/(len(counts)*width*(width-1))
    rho=max(0.,min(1.,(cross-mean*mean)/(mean*(1-mean)))) if 0<mean<1 else 0.
    return mean,rho


def estimate_rate(p,rho,seen,positive):
    return ((1-rho)*p+rho*positive)/(1-rho+rho*seen) if seen else p


def cross_validate_counts(counts,width):
    """Leave a layout out, then predict the next release after each prefix.

    By exchangeability sum analytically over all without-replacement
    prefixes. This uses historical *reported* releases, not evaluator labels.
    """
    from math import comb
    baseline=adaptive=0.
    for i,count in enumerate(counts):
        p,rho=panel_parameters(counts[:i]+counts[i+1:],width)
        for n in range(1,width):
            for y in range(max(0,n+count-width),min(count,n)+1):
                mass=comb(count,y)*comb(width-count,n-y)/comb(width,n)
                truth=(count-y)/(width-n)
                q=estimate_rate(p,rho,n,y)
                baseline+=mass*(p*p+truth*(1.-2*p))
                adaptive+=mass*(q*q+truth*(1.-2*q))
    scale=len(counts)*(width-1)
    return baseline/scale,adaptive/scale


def update_joint(groups,plan,schema,group,facts,field,history,options):
    """Update a joint return law from the mission's already accepted readings.

    Each historical panel contributes at most once. Repeated or permuted
    image sets carry no additional layout weight. Preserve actual service
    time with each answer and keep censoring and failure mass unchanged.
    """
    if (not options.get("observed_rate") or plan.named or plan.collective
            or len(group)!=1 or group[0] not in plan.order):
        return groups,{}
    observed=[facts[k] for k in plan.order if k in facts]
    if not observed or any(type(v) is not bool for v in observed):
        return groups,{}
    width=len(plan.order)
    panels={}
    for row in history:
        if row["field"]==field and row["n"]==width and row["status"]=="complete":
            sample=Sample("panel",row["block"],row["duration"],tuple(row["outcome"]))
            signs=project(plan,schema,plan.order,field,sample)
            if signs is not None:
                panels.setdefault(sample.block,set()).add(sum(signs))
    counts=tuple(sorted(next(iter(v)) for v in panels.values() if len(v)==1))
    if len(counts)<=options["min_rows"] or width<=1:
        return groups,{"rate_update":"sparse-panels"}
    baseline,updated=cross_validate_counts(counts,width)
    p,rho=panel_parameters(counts,width)
    note=dict(layouts=len(counts),base=p,correlation=rho,seen=len(observed),positive=sum(observed),
              loo_base=baseline,loo_adaptive=updated)
    if not updated<baseline or not 0<rho<1 or not 0<p<1:
        return groups,dict(rate_update="preserve",rate=note)
    q=estimate_rate(p,rho,len(observed),sum(observed))
    note["adjusted"]=q
    factors={}
    for row in groups["empirical"]:
        signs=project(plan,schema,group,field,row)
        if signs is not None:
            factors[row.key]=q/p if signs[0] else (1-q)/(1-p)
    posterior={}
    for name,values in groups.items():
        mass=sum(v.weight for v in values if v.key in factors)
        norm=sum(v.weight*factors[v.key] for v in values if v.key in factors)
        if not mass or not norm:
            posterior[name]=values
        else:
            posterior[name]=[replace(v,weight=v.weight*factors[v.key]*mass/norm)
                             if v.key in factors else v for v in values]
    return posterior,dict(rate_update="updated",rate=note)


def candidates(plan,group,facts,routes,allowed,current,later,stored,options):
    """Every program has one fixed leading action. It cannot see a reply."""
    if not plan.advance:
        return ()
    next_sites={route[1][0] for route in routes if len(route)>1}
    # Batched primary questions can also leave a legal camera at the
    # last stop. The last photograph is not itself a released reading.
    local=opposite(group[-1]) if group and group[-1] in plan.order else None
    flexible=(later and plan.delay and not options.get("disable_defer") and not plan.named
              and not plan.collective and not plan.batch and not plan.combine_follow
              and options.get("reopen_local") and len(group)==1 and local in plan.follow
              and any((local,) in route[1:] for route in routes))
    pack=bool(group_prefix(plan,group,later,options) and set(plan.order)<=set(facts)|set(group)
              and any(facts.get(opposite(k)) is True and k not in facts for k in plan.follow))
    if (local not in next_sites and not (flexible or pack) or local not in allowed or local==current or local in stored):
        local=None
    # B must be actual future work from this same proposal, not merely a
    # nearby pose. An unreleased second view of some other object is not B.
    forward={k for k in next_sites if k in allowed and k!=local and k!=current
             and k not in stored and (k in plan.order or facts.get(opposite(k)) is True)}
    out=[]
    can_forward=not options.get("disable_forward")
    if local and not options.get("disable_material"):
        out.append(Prefix("P",(local,),later))
        if can_forward and not options.get("disable_second_leg") and (not later or flexible or pack):
            for target in sorted(forward):
                out.append(Prefix("P+G",(local,target),later))
    if (options.get("row_material") and not options.get("disable_material")
            and plan.batch and group==plan.order and len(group)>1 and not facts and not stored
            and current==group[-1] and plan.follow_open and not plan.named and not plan.collective
            and plan.delay and not options.get("disable_defer") and not plan.combine_follow
            and not plan.priority and not plan.immediate_follow):
        # Every related S photograph must already have been issued. Permission
        # to take an additional picture is evaluated by the live camera.
        # Each candidate has one pose and the same signed obligations.
        for k in reversed(group[:-1]):
            dest=opposite(k)
            if dest in next_sites and dest in plan.follow and dest in allowed:
                out.append(SurveyVisit("P",(dest,),later))
    for target in sorted(forward):
        if not can_forward:
            continue
        out.append(Prefix("G",(target,),later))
        # A known return visit can be made the next check irrespective of
        # the last primary verdict. Do not reserve an unconfirmed answer.
        if (options.get("serve_known") and plan.follow_open and plan.delay and later
                and not plan.named and not plan.collective and not plan.combine_follow
                and not options.get("disable_defer") and not stored and target in plan.follow
                and group[0] in plan.order and set(plan.order)<=set(facts)|set(group)
                and facts.get(opposite(target)) is True and any(
                    len(t)>1 and t[1]!=(target,) for t in routes)):
            ordered=(target,)+tuple(k for k in plan.follow if k!=target)
            out.append(Prefix("G",(target,),later,ordered,True))
        if (plan.delay and not later and not options.get("disable_defer")
                and not options.get("keep_pending_order") and not plan.named
                and not plan.collective and not plan.combine_follow and group[0] in plan.order
                and plan.next(facts,True)==group and not stored and group!=(plan.priority,)):
            out.append(Prefix("G",(target,),True))
            # An omitted follow-up preference must not silently pin a
            # forward pass to the same order on the way home. Compare a
            # second *conditional* program, not an oracle route picked
            # after learning which stations will need extra evidence.
            if (options.get("return_sweep") and plan.follow_open
                    and target in plan.order and target not in facts):
                back=tuple(opposite(k) for k in reversed(plan.order))
                if back!=plan.follow and set(back)==set(plan.follow):
                    out.append(Prefix("G",(target,),True,back))
    return tuple(out)



class Calendar:
    """Price residual completion from the actual pose and the same paid request.

    Suffix services shared by both schedules use the *same* clock on a
    comparison. Unsupported common services get their upper bound. They
    can cancel only after both hard bounds pass with that full duration.
    """
    def __init__(self,plan,schema,frame,costs,options,age,stored=()):
        self.plan,self.schema,self.frame=plan,schema,frame
        self.costs,self.options,self.age=costs,options,age
        self.stored=frozenset(stored)
        self.shot=median(costs.shots)
        self.legs={}
        self.reads={}
        self.tails={}
        self.extrapolated=set()
        self.retained={}
        self.losses={}
        self.unobserved=set()
        self.risk_cache={}
        self.surfaces={}
        self.return_penalties={}
        self.duos={}
        self.quoted_cells=0
        self.exact_signals={}

    def changed_home(self,program,old,new,service):
        """A negative last receipt leaves an early flight at another home origin."""
        if (not self.options.get("stage_cost") or not program.visits or service<=0.
                or len(old)>1 or len(new)>1 or len(program.visits)!=1):
            return 0.
        site=program.visits[0]
        if site not in self.return_penalties:
            from .phase_history import home_stress
            self.return_penalties[site]=home_stress(self.costs,self.frame.at,site,self.options["min_rows"])
        return self.return_penalties[site]

    def move(self,a,b):
        if (a,b) not in self.legs:
            if not hasattr(self.costs,"front_duration"):
                value=self.costs.travel(a,b)
            else:
                value=self.costs.front_duration(a,b,self.options["min_rows"])
                if isinstance(value,tuple):
                    value=value[0]
            if not (isfinite(value) and value>=0):
                raise ValueError("Unknown motion cost")
            self.legs[a,b]=value
        return self.legs[a,b]

    def service(self,group):
        key=role(self.plan,self.schema,group),len(group)
        if key not in self.reads:
            rows=[r for r in self.costs.prior.get("two_views",()) if
                  (r["field"],r["n"])==key and r["status"]=="complete"]
            supported=len({r["block"] for r in rows})>=self.options["min_rows"]
            if not supported:
                self.extrapolated.add(key)
            self.reads[key]=(median(r["duration"] for r in rows) if supported
                             else self.options["service_bound"])
            past=[r for r in self.costs.prior.get("two_views",())
                  if (r["field"],r["n"])==key]
            # Treat observed missing readings as unrecovered in the
            # adverse scenario. This is a stress test, not an independence
            # assumption or a statistical upper confidence bound.
            self.losses[key]=(sum(v["status"]!="complete" for v in past)/len(past)
                              if past else None)
            if self.losses[key] is None:
                self.unobserved.add(key)
        return self.reads[key]

    def tail(self,pose,sources,remaining):
        key=pose,sources,remaining
        if key not in self.tails:
            t=0.
            for part in remaining:
                for site in part:
                    if site in sources and (pose==site or len(part)==1 or
                            self.options.get("retained_group") and site==part[0] and pose==part[1]):
                        continue
                    t+=self.move(pose,site)+self.shot
                    pose=site
                t+=self.service(part)
            self.tails[key]=t+self.move(pose,"H")
        return self.tails[key]

    def exposure_risk(self,remaining):
        if remaining not in self.risk_cache:
            total=0.
            for group in remaining:
                self.service(group)
                k=role(self.plan,self.schema,group),len(group)
                loss=self.losses[k]
                if (self.options.get("strict_tail_support") and (loss is None or k in self.extrapolated)):
                    # An unsupported shared continuation cannot contribute
                    # positive wall-time credit in a width comparison.
                    total+=1.
                elif (self.options.get("support_groups") and len(group)>1
                        and (loss is None or k in self.extrapolated or unsupported_follow(
                            self.plan,[(group,)],self.schema,self.costs,self.options))):
                    # If the policy changes a multi-view tail, no positive
                    # timing credit on a branch with unknown delivery risk.
                    total+=1.
                elif loss is not None:
                    total+=loss
            self.risk_cache[remaining]=min(1.,total)
        return self.risk_cache[remaining]

    def visible_after(self,world,path):
        """A comparison key for the *next* window, never a launch rule.

        Today's pending group will be known then. Later images will not.
        Rank/tie bits don't exist until all measurements are in.
        """
        if self.plan.collective:
            if any(k in self.plan.order for part in path[1:] for k in part):
                return ()
            return tuple(world[k] for k in self.plan.order)
        if self.plan.named:
            return tuple(world[k] for k in path[0] if k.startswith("S"))
        return tuple(world[k] for k in path[0] if k in self.plan.order)

    def by_receipt(self,paths,tags):
        grouped={}
        for path,tag in zip(paths,tags):
            grouped.setdefault(tag,[]).append(path)
        return {tag:self.guaranteed(group) for tag,group in grouped.items()}

    def guaranteed(self,paths):
        """Which successor was already certain at the *next* request?

        Consider all legal worlds consistent with that newly released
        question, including ones with zero historical probability. No
        condition that is only revealed by that question can release a leg.
        """
        links={}
        for path in paths:
            if len(path)>1:
                links.setdefault(path[1],set()).add(path[2][0] if len(path)>2 else None)
        return {k:next(iter(v)) for k,v in links.items() if len(v)==1 and None not in v
                and not (self.plan.gated and opposite(next(iter(v))) in k)}

    def transferable(self,pose,sources,tail,successors):
        """A reference may use an upcoming wait to do the same physical work.
        Reaching B now can foreclose a later opportunity rather than save
        a full leg. Only the immediate, already known job is considered.
        """
        if not successors or len(tail)<2 or self.options.get("disable_forward"):
            return 0.
        first=tail[0]
        nxt=successors.get(first)
        if (not nxt or nxt in sources or any(k in sources and k!=pose for k in first)
                or first[-1]==nxt):
            return 0.
        key=(first,nxt)
        if key not in self.surfaces:
            duration=self.service(first)
            job=role(self.plan,self.schema,first),len(first)
            if job in self.extrapolated:
                duration=0.
            elif self.options.get("require_write"):
                # The body waits for local submission even when the
                # history contains a long connection setup.
                windows=[(v["block"],post_write(v)) for v in self.costs.prior.get("two_views",())
                         if (v["field"],v["n"])==job and v["status"]=="complete"
                         and post_write(v) is not None]
                if len({k for k,_ in windows})>=self.options["min_rows"]:
                    duration=median(t for _,t in windows)
                elif not reservation_basis(self.costs.prior.get("two_views",()),*job,self.options):
                    duration=0.
                # Otherwise keep the full historical time as an optimistic
                # debit for an opportunity the incumbent might retain.
            self.surfaces[key]=min(duration,self.move(first[-1],nxt)+self.shot)
        return self.surfaces[key]

    def knots(self,program):
        """Times at which a pending receipt can change pose or saved views."""
        t=0.
        pose=self.frame.at
        cuts=[0.]
        for target in program.visits:
            t+=self.move(pose,target)
            cuts.append(t)
            t+=self.shot
            cuts.append(t)
            pose=target
        return cuts

    def terms(self,program,route,service,links=None):
        """Physical prefix, suffix and optional next wait for this clock cell.

        Within adjacent arrival/shutter boundaries every source, next
        question and pose is identical for the SAME conditional path.
        Durations, signs and failure mass stay paired in individual samples.
        """
        t=0.
        pose=self.frame.at
        sources=self.stored
        for i,site in enumerate(program.visits):
            if t>=service:
                break
            t+=self.move(pose,site)
            pose=site
            if t<service:
                t+=self.shot
                sources=sources|{site}
            elif i>0 and len(route)>1 and route[1][0] in sources:
                t+=self.shot
                sources=sources|{site}
        packed=bool(self.options.get("retained_group") and len(route)==2
                    and len(route[1])>1 and route[1][0] in sources and route[1][1]==pose)
        if sources:
            sources=frozenset(k for k in sources if k==pose and len(route)>1 and (
                  route[1][0]==k or self.retained.get((route[1],k),False) or packed)
                  or k!=pose and len(route)>1 and (route[1]==(k,) or packed and route[1][0]==k))
        spare=self.transferable(pose,sources,route[1:],links) if links else 0.
        price=self.tail(pose,sources,route[1:])
        if (program.mode=="W" and self.options.get("retained_group") and self.plan.combine_follow
                and self.plan.follow_implicit and len(route)==2 and len(route[1])>1
                and set(route[1])<=set(self.plan.follow)):
            # The waiting reference is allowed the cheapest remaining
            # physical ordering too, for each actual release, not a
            # forced trip back to the start of the row.
            from itertools import permutations
            price=min(price,min(self.tail(pose,sources,(seq,)) for seq in permutations(route[1])))
        return t,price,spare

    def price(self,program,route,sample,*,repairable=True,examine=None):
        H=self.frame.seconds
        if (sample.status not in ("complete","unresolved") or
                sample.status=="unresolved" and not (self.frame.repair_available and repairable)):
            return Price(H,H,1.,1.)
        service=max(0.,sample.duration-self.age)
        t,tail,spare=self.terms(program,route,service,examine[0] if examine is not None else None)
        if examine is not None:
            examine[1]=spare
        t=max(t,service)
        if sample.status=="unresolved":
            t+=self.options["service_bound"]
        t+=tail
        loss=float(t>H)
        return Price(min(t,H),min(t,H),loss,loss)


def score_cell(calendar,reference,candidate,paths,old,new,service):
    for a,b,tag in paths:
        start,tail,lost=calendar.terms(reference,a,service,old[tag])
        begin,end,kept=calendar.terms(candidate,b,service,new[tag])
        cost=max(0.,lost-kept)+calendar.changed_home(candidate,a,b,service)
        # For two purchased shutters only, the final pair can switch to
        # grouped service. Before the second shutter a receipt has priority.
        # Keep an identical physical suffix and the full branch-specific
        # baseline whenever either photo is not due.
        alt=cost
        if (calendar.duos and service>begin and a==b and len(a)==3
                and len(a[1])==len(a[2])==1 and a[2]==candidate.visits):
            gain=calendar.duos.get((a[1][0],a[2][0]))
            if gain is not None:
                alt=max(0.,tail-end-gain)
                calendar.quoted_cells+=int(abs(alt-cost)>1e-9)
        yield start,tail,begin,end,cost,1.-calendar.exposure_risk(a[1:]),alt


def price_cell(terms,sample,service,frame,repair_cost):
    """Reuse only the clock-independent part. Reapply each exact deadline."""
    if (sample.status not in ("complete","unresolved")
            or sample.status=="unresolved" and not frame.repair_available):
        return 0.,0.,0.
    H=frame.seconds
    repair=repair_cost if sample.status=="unresolved" else 0.
    gain,risk,largest=float("inf"),-1.,0.
    for start,tail,begin,end,cost,available,released in terms:
        if sample.status=="complete":
            cost=released
        x=(start if start>service else service)+repair+tail
        y=(begin if begin>service else service)+repair+end
        if x>H or y>H:
            d=min(x,H)-min(y,H)
            risk=max(risk,float(y>H)-float(x>H))
        else:
            d=x-y-cost
            if cost>largest:
                largest=cost
            if risk<0.:
                risk=0.
        value=d if d<0 else available*d
        if value<gain:
            gain=value
    return gain,risk,largest


def compare(reference,candidate,worlds,routes,other,group,schema,field,groups,calendar,*,until,
            by_count=False):
    """Eq. 5–6. Pair on each still possible future before reducing the set.

    The min/max below is over uncertain *environments*, never a choice
    of actions made with knowledge of an unobserved condition.
    """
    plan=calendar.plan
    data={}
    compatible={}
    distributions={}
    observed=bool(calendar.options.get("panel_outcomes") and len(group)>1 and
                  tuple(group)==tuple(plan.order) and not plan.collective and
                  not plan.named and use_observations(calendar,field,len(group)))
    protect=calendar.options.get("protect_next_wait",False)
    tags=tuple(calendar.visible_after(w,a) if protect else () for w,a in zip(worlds,routes))
    original_links=calendar.by_receipt(routes,tags) if protect else {():{}}
    changed_links=calendar.by_receipt(other,tags) if protect else {():{}}
    if (calendar.options.get("ready_pair_bound") and
            calendar.options.get("reuse_intervals") and calendar.stored=={calendar.frame.at}
            and candidate.mode=="G" and len(candidate.visits)==1 and len(group)==1
            and opposite(group[0])==calendar.frame.at and not candidate.follow):
        old,dest=calendar.frame.at,candidate.visits[0]
        # All possible continuations still require dest. No photograph
        # from an unknown branch is spent in this admission check.
        if (all((dest,) in r[1:] for r in routes)
                and any(r[1:]==((old,),(dest,)) for r in routes)):
            from .ready_pair import forecast
            calendar.duos[old,dest]=forecast(calendar,old,dest,until)
    largest=0.
    # Acquiring a grouped photo first need not change the question order.
    # MaterialWork.question restores the approved field order by ID.
    if any(sorted(map(sorted,a[1:]))!=sorted(map(sorted,b[1:])) for a,b in zip(routes,other)):
        return {"excluded":"different-unpriced-services"}
    if candidate.visits:
        final=candidate.visits[-1]
        # No assumption about a later response when deciding to retain B.
        for head in {b[1] for b in other if len(b)>1}:
            calendar.retained[head,final]=all(len(b)>2 and b[2]==(final,)
                                  for b in other if len(b)>1 and b[1]==head)
    from bisect import bisect_left
    cache={}
    use_cells=calendar.options.get("reuse_intervals",False)
    fast=bool(use_cells and calendar.options.get("local_reduction") and len(group)==1)
    if fast:
        from .paired_cells import dominated,weighted
        upper=max(v.duration-calendar.age for v in groups["empirical"])
    cuts=sorted(calendar.knots(reference)+calendar.knots(candidate)) if use_cells else []
    for s in groups["empirical"]:
        if perf_counter()>=until:
            return {"excluded":"calculation-limit"}
        if fast and len(s.outcome)==1 and type(s.outcome[0]) in (float,int,str,bool):
            key=group,field,s.status,type(s.outcome[0]),s.outcome[0]
            if key not in calendar.exact_signals:
                calendar.exact_signals[key]=project(plan,schema,group,field,s)
            signs=calendar.exact_signals[key]
        else:
            signs=project(plan,schema,group,field,s)
        response=(signs,s.context) if by_count else signs
        if response not in compatible:
            compatible[response]=set((a,b,tag) for w,a,b,tag in zip(worlds,routes,other,tags)
                      if (signs is None or sorted(w[k] for k in group)==sorted(signs)) and
                         (not by_count or not s.context or sum(w[k] for k in plan.order)==s.context[0]))
        paths=compatible[response]
        if not paths:
            return {"excluded":"incompatible-returns"}
        if use_cells:
            # bisect_left assigns exact arrival to the no-photo side
            # and exact shutter completion to the no-next-leg side.
            service=max(0.,s.duration-calendar.age)
            key=response,bisect_left(cuts,service)
            if key not in cache:
                cache[key]=tuple(score_cell(calendar,reference,candidate,paths,original_links,changed_links,service))
                if fast:
                    cache[key]=dominated(cache[key],calendar.frame.seconds,upper,calendar.options["service_bound"])
            gain,risk,debit=price_cell(cache[key],s,service,calendar.frame,calendar.options["service_bound"])
            if observed and signs is not None and len(paths)>1:
                # Keep the measured service AND entire returned vector.
                # In a second scenario randomize its placement, never its
                # cardinality. Safety still considers every possible world.
                # Only a fully covered primary sweep has no unresolved
                # exogenous bit after this one call.
                by_sign={tuple(w[k] for k in group):(a,b,tag)
                         for w,a,b,tag in zip(worlds,routes,other,tags)
                         if sorted(w[k] for k in group)==sorted(signs)}
                if signs not in by_sign or set(by_sign.values())!=paths:
                    return {"excluded":"unbound-observed-outcome"}
                vectors={}
                for bits,path in by_sign.items():
                    specific=("full",bits,key[1])
                    if specific not in cache:
                        cache[specific]=tuple(score_cell(calendar,reference,candidate,(path,),
                                                         original_links,changed_links,service))
                    vectors[bits]=price_cell(cache[specific],s,service,calendar.frame,
                                             calendar.options["service_bound"])[0]
                distributions[s.key]=(gain,sum(vectors.values())/len(vectors))
                gain=vectors[signs]
            if s.status=="unresolved" or by_count and not s.context:
                gain,risk=min(gain,0.),max(risk,0.)
            largest=max(largest,debit)
            data[s.key]=gain,risk
            continue
        gain,risk=float("inf"),-1.
        for a,b,tag in paths:
            old=[original_links[tag],0.]
            new=[changed_links[tag],0.]
            left=calendar.price(reference,a,s,examine=old if protect else None)
            right=calendar.price(candidate,b,s,examine=new if protect else None)
            difference=left.lower-right.upper
            if not (left.failure_high or right.failure_high):
                difference-=calendar.changed_home(candidate,a,b,max(0.,s.duration-calendar.age))
            if protect and not (left.failure_high or right.failure_high):
                # Stress the change without ever rewarding it for a future
                # launch. We only debit a possible loss to the reference.
                foregone=max(0.,old[1]-new[1])
                largest=max(largest,foregone)
                difference-=foregone
            # A later failed service ends both paired programs at H.
            # Never credit time saved on that mass. Protect the negative
            # case too, without diluting it by predicted outages.
            stress=calendar.exposure_risk(a[1:])
            gain=min(gain,difference,(1.-stress)*difference)
            risk=max(risk,right.failure_high-left.failure_low)
        if s.status=="unresolved":
            # A second missing reply ends the job, with no positive credit.
            gain=min(gain,0.)
            risk=max(risk,0.)
        data[s.key]=gain,risk
    if fast and not distributions:
        gains,risks=weighted(groups,data)
    else:
        gains,risks={},{}
        for k,history in groups.items():
            weight=sum(s.weight for s in history)
            gains[k]=sum(data[s.key][0]*s.weight for s in history)/weight
            if distributions:
                gains["permuted-"+k]=sum(distributions.get(s.key,(None,data[s.key][0]))[1]*s.weight
                                          for s in history)/weight
            risks[k]=sum(data[s.key][1]*s.weight for s in history)/weight
    # The prefix involving two separate launches must also pay for a
    # second dispatch check after the first shutter closes.
    net=min(gains.values())-max(1,len(candidate.visits))*calendar.options["compute_ms"]*.001
    delta=max(risks.values())
    return dict(gain_s=net,risk_delta=delta,foregone_s=largest,worst_gain_group=min(gains,key=gains.get),
                preserved_outcomes=len(distributions),permuted=gains.get("permuted-empirical"),
                empirical=gains["empirical"],accepted=net>calendar.options["margin"] and delta<=0.)


def use_observations(calendar,field,width):
    return (calendar.options.get("reuse_intervals") and
            (field,width) in map(tuple,calendar.costs.prior.get("observed_shapes",())))


def unsupported_follow(plan,routes,schema,costs,opt):
    """A proposed D packet needs its own historical attachment contract.

    Do not borrow counts for the same word from a different sensor, or
    for a single image when the job combines two. Single-site original
    work and a synchronous execution of the GPT plan remain available.
    """
    if not plan.combine_follow or not opt.get("support_groups"):
        return ()
    sizes=sorted({len(group) for route in routes for group in route
                  if len(group)>1 and set(group)<=set(plan.follow)})
    if not sizes or not plan.gated or not getattr(schema,"second",None):
        return tuple(sizes)
    shapes=costs.prior.get("camera_shapes",{})
    from .scalar_read import shape
    if (not opt.get("scalar_camera") or not opt.get("typed_camera")
            or shapes.get(schema.second)!=shape(schema,schema.second)):
        return tuple(sizes)
    block={}
    for n in sizes:
        matching=[v for v in costs.prior["two_views"] if v["n"]==n and
                  v["field"]==schema.second and v.get("shape")==shapes[schema.second]]
        if (len({v["block"] for v in matching})<opt["min_rows"]
                or any(v["status"]!="complete" or post_write(v) is None
                       or not 0<v["duration"]<=opt["service_bound"] for v in matching)):
            continue
        # Timing support alone cannot validate a changed batch. Require
        # agreement of the identical images in both actual read modes.
        trusted={v["block"] for v in costs.prior.get("detail_pairs",())
                 if v["shape"]==shapes[schema.second] and v["agree"] and len(v["each"])==n}
        block[n]=all(v["block"] in trusted for v in matching)
    return tuple(n for n in sizes if not block.get(n))


def group_prefix(plan,group,later,options):
    return bool(options.get("retained_group") and options.get("typed_camera")
                and options.get("independent_follow") is True
                and later and plan.delay and plan.advance and plan.finish
                and not options.get("disable_defer") and plan.combine_follow and plan.follow_implicit
                and not plan.named and not plan.collective and not plan.batch
                and len(group)==1 and group[0]==plan.order[-1] and not plan.priority
                and not plan.immediate_follow)


def known_collection(plan,group,later,facts,frame,schema,costs,options,allowed,until):
    """One conditional order after the last pending primary.

    The optional site is never treated as a required destination. All
    alternatives use the same order of today's confirmed sites, whether
    the unknown is admitted or not. Minimize worst additional motion
    over the two possible starting poses. This is a proposal only.
    """
    if (not options.get("price_collection") or not group_prefix(plan,group,later,options)
            or frame.at!=group[0] or not frame.pending or not costs.shots
            or options.get("disable_experience") or not options.get("schedule_released")
            or set(plan.order)-set(facts)!=set(group) or set(facts)-set(plan.order)):
        return plan
    from itertools import permutations
    local=opposite(group[0])
    known=tuple(k for k in plan.follow if facts.get(opposite(k)) is True and k not in facts)
    if (not 2<=len(known)<=3 or not set(known)<=set(allowed)
            or any(type(v) is not bool for v in facts.values())):
        return plan
    cal=Calendar(plan,schema,frame,costs,options,0.)
    origins=(frame.at,local) if local in allowed else (frame.at,)
    candidates={}
    for seq in permutations(known):
        if perf_counter()>=until:
            return plan
        suffix=sum(cal.move(x,y) for x,y in zip(seq,seq[1:]))+cal.move(seq[-1],"H")
        candidates[seq]=tuple(cal.move(pose,seq[0])+suffix for pose in origins)
    lower=tuple(min(t[i] for t in candidates.values()) for i in range(len(origins)))
    def regret(seq):
        return max(a-b for a,b in zip(candidates[seq],lower))
    best=min(candidates,key=regret)
    if regret(known)-regret(best)<=options["margin"]:
        return plan
    tail=tuple(k for k in plan.follow if k not in known)
    return replace(plan,follow=best+tail)


def local_order(plan,group,program,options):
    """With the entire first batch pending, an adjacent optional check
    can lead the follow-up acquisition order if it becomes required.
    Preserve the original grouping, coverage and reporting obligations.
    """
    if (program.mode in ("P","P+G") and group_prefix(plan,group,program.later,options)
            and program.visits and program.visits[0]==opposite(group[0])
            and program.visits[0] in plan.follow):
        site=program.visits[0]
        return replace(plan,follow=(site,)+tuple(k for k in plan.follow if k!=site))
    if (program.mode.startswith("P") and program.later and len(group)==1 and plan.delay
            and options.get("reopen_local") and not options.get("disable_defer")
            and not plan.named and not plan.collective and not plan.batch and not plan.combine_follow
            and group[0] in plan.order and opposite(group[0])==program.visits[0]):
        return replace(plan,immediate_follow=program.visits[0])
    if program.follow:
        if program.released_first:
            expected=program.visits+tuple(k for k in plan.follow if k not in program.visits)
            enabled=options.get("serve_known")
        else:
            expected=tuple(opposite(k) for k in reversed(plan.order))
            enabled=options.get("return_sweep")
        if (program.mode!="G" or not program.later or not plan.delay or plan.named
                or not plan.follow_open or not enabled or options.get("disable_defer")
                or plan.collective or plan.combine_follow
                or sorted(program.follow)!=sorted(plan.follow)
                or program.follow!=expected):
            raise ValueError("Unverified deferred order")
        return replace(plan,follow=program.follow)
    if (program.mode=="P" and plan.delay and plan.follow_open and not options.get("disable_defer")
            and len(group)>1 and not plan.named
            and set(group)<=set(plan.order) and program.visits[0] in plan.follow):
        site=program.visits[0]
        return replace(plan,follow=(site,)+tuple(k for k in plan.follow if k!=site))
    return plan


def select(plan,facts,later,frame,schema,costs,options,age,allowed,*,stored=(),until=None,remote=None):
    """The answer is advisory until revalidated at the real departure gate."""
    start=perf_counter()
    limit=start+options["compute_ms"]*.001 if until is None else until
    # Each candidate still needs a full, independent proof. Reserve a
    # small tail for validating the chosen first leg at dispatch. Do not
    # change the fixed-priority ablation or its enumeration order.
    phased=bool(options.get("staged_quotes") and not options.get("disable_experience"))
    price_until=limit-.05*max(0.,min(limit-start,options["compute_ms"]*.001)) if phased else limit
    group=plan.next(facts,later)
    ref=Prefix("W",(),later)
    result=dict(selected="W",delayed=later,elapsed=age,alternatives=[],scores={},checks={})
    def finish(why):
        result.update(why=why,compute_s=perf_counter()-start)
        if perf_counter()>=limit:
            result.update(selected="W",why="calculation-limit",delayed=later)
        return result
    if (not frame.pending or not group or not plan.advance or not costs.shots or
            (remote is not None and (not options.get("schedule_historical") or
             len(group)!=1 or group[0]==remote or remote not in costs.goals or remote=="H"))
            or (not stored and frame.at!=(group[-1] if remote is None else remote))
            or (stored and frame.at not in stored)):
        return finish("unbound-or-not-pending")
    field=role(plan,schema,group)
    if isinstance(field,tuple) and field[:1]==("mixed",):
        return finish("await-mixed-receipt")
    if getattr(plan,"bundle",())==group:
        return finish("await-remainder-receipt")
    if stored and plan.batch and group==plan.order and not facts and remote is None:
        # A generalised first visit must not accidentally enable a second
        # local P that assumes the *original* pose is still occupied.
        if options.get("second_visit"):
            from .second_visit import opportunity,quote
            sites=opportunity(plan,frame,facts,later,schema,options,allowed,stored)
            result=quote(plan,frame,schema,costs,options,later,age,sites,limit)
            return finish(result["why"])
        if options.get("row_material"):
            return finish("single-visit-only")
    worlds=tuple(plan.active_bits(facts))
    tours=tuple(plan.route(facts,w,later) for w in worlds)
    choices=candidates(plan,group,facts,tours,allowed,frame.at,later,stored,options)
    result["alternatives"]=[k.label for k in choices]
    edges={}
    def check(program,paths):
        witness=reserve(set(paths),frame,costs.goals,options,program,stored,until=limit,legs=edges,
                        historical=remote is not None,restore_at=remote)
        result["checks"][program.label]=witness
        return witness["ok"]
    if not check(ref,tours):
        return finish("no-certified-reference")
    if not choices:
        return finish("no-authorized-change")
    valid={}
    cache={(plan,later):tours} if phased else {}
    for program in choices:
        alt=local_order(plan,group,program,options)
        if phased:
            # Only identical future programs share this one local expansion.
            # Never share a certificate, candidate, or score across events.
            key=alt,program.later
            if key not in cache:
                cache[key]=tuple(alt.route(facts,w,program.later) for w in worlds)
            paths=cache[key]
        else:
            paths=tours if program.later==later and alt==plan else tuple(
                alt.route(facts,w,program.later) for w in worlds)
        if check(program,paths):
            valid[program]=paths
    if not valid:
        return finish("no-joint-continuation")
    if options.get("fixed_pending"):
        from .pending_controls import permitted
        chosen=permitted(valid,options["fixed_pending"],group)
        if chosen is not None:
            result.update(selected=chosen.label,target=chosen.visits[0],visits=chosen.visits,
                           delayed=chosen.later,proof=result["checks"][chosen.label],
                           return_order=chosen.follow)
        return finish("fixed-pending")
    if options.get("always_required"):
        # Development control. Same reserve and live departure checks.
        # Prefer any universally necessary next move without consulting
        # its predicted value. No optional or speculative D is granted.
        for first,paths in valid.items():
            if (first.mode=="G" and not first.follow and not first.released_first
                    and len(first.visits)==1 and first.visits[0] in plan.order
                    and paths==tours and all(route[1:2]==(first.visits,) for route in tours)):
                result.update(selected=first.label,target=first.visits[0],visits=first.visits,
                      delayed=first.later,proof=result["checks"][first.label],return_order=first.follow)
                return finish("always-required")
    if set(plan.order)<=set(facts)|set(group) and set(group)<=set(plan.order):
        missing=unsupported_follow(plan,(r[1:] for r in tours),schema,costs,options)
        if missing:
            result.update(unpriced_follow=missing)
            return finish("unmeasured-follow-contract")
    if options.get("disable_experience"):
        # Ablation only. Use the published stable enumeration order, with
        # exactly the same generated and certified interventions.
        first=next(iter(valid))
        result.update(selected=first.label,target=first.visits[0],visits=first.visits,
                      delayed=first.later,proof=result["checks"][first.label],return_order=first.follow)
        return finish("fixed-priority")
    groups,diagnostic=support(plan,facts,group,field,costs.prior.get("two_views",()),age,options)
    result.update(diagnostic)
    if not groups and plan.named and options.get("roster_tail"):
        from .finite_search import same_success
        groups,extra=same_success(costs.prior.get("two_views",()),plan,schema,group,facts,
                                  age,options,diagnostic)
        result.update(extra)
    if not groups:
        return finish("no-history-support")
    unshifted=groups
    count_report={}
    if options.get("last_reading") and costs.prior.get("last_reading"):
        from .release_count import condition_services
        groups,count_report=condition_services(groups,costs.prior.get("two_views",()),plan,
                            schema,group,facts,field,costs.prior["last_reading"],options)
        result.update(count_report)
    if groups is unshifted:
        groups,correction=update_joint(groups,plan,schema,group,facts,field,
                                       costs.prior.get("two_views",()),options)
    else:
        correction={}
    result.update(correction)
    original_risk=groups
    if options.get("finite_search") and plan.named:
        from .finite_search import estimate
        groups,fit=estimate(groups,plan,schema,field,group,facts,age,
                            costs.prior.get("two_views",()),options,diagnostic)
        result.update(fit)
    calendar=Calendar(plan,schema,frame,costs,options,age,stored)
    accepted=[]
    projections={}
    queue=list(valid.items())
    if phased:
        queue.sort(key=lambda pair:len(pair[0].visits))
    for program,paths in queue:
        if phased and perf_counter()>=price_until:
            result["scores"][program.label]={"excluded":"quote-window-ended"}
            continue
        if len(program.visits)>1:
            # When the entry quote would need a second go-ahead, check
            # its predicted state using the same history, never the actual
            # future return. A dropped second leg earns no advance credit.
            local,target=program.visits
            if local not in projections:
                leg=calendar.move(frame.at,local)
                first=leg+calendar.shot
                projected=replace(frame,at=local,motion=frame.motion-leg,seconds=frame.seconds-first)
                if phased:
                    live,coverage=support(plan,facts,group,field,costs.prior.get("two_views",()),
                                          age+first,options)
                    if not live:
                        result.update(after_local=dict(selected="W",why="no-history-support",
                                                       support=coverage["blocks"]))
                        result["scores"][program.label]={"excluded":"no-supported-second-leg"}
                        continue
                successor=select(local_order(plan,group,program,options),facts,later,
                                 projected,schema,costs,options,
                                 age+first,allowed,stored=(local,),until=price_until,remote=remote)
                projections[local]=successor
            second=projections[local]
            result.update(after_local=dict(selected=second["selected"],why=second["why"],
                                           support=second.get("blocks",0)))
            if second["selected"]=="W" or second.get("target")!=target:
                result["scores"][program.label]={"excluded":"no-supported-second-leg"}
                continue
        price_groups=groups
        if options.get("prefix_history"):
            from .prefix_history import applicable,conditional
            if applicable(plan,group,facts,program,tours,paths,options):
                joint,audit=conditional(plan,facts,schema,costs.prior.get("stage_series",()),
                                      age,options,price_until,written=diagnostic["age_from"]=="local-write")
                result.update(prefix_estimate=audit)
                if joint:
                    price_groups=joint
        score=compare(ref,program,worlds,tours,paths,group,schema,field,price_groups,calendar,until=price_until,
                      by_count=price_groups is not groups)
        if count_report.get("count_update")=="reweighted" and score.get("accepted"):
            baseline=compare(ref,program,worlds,tours,paths,group,schema,field,
                             unshifted,calendar,until=price_until)
            score["initial_risk"]=baseline.get("risk_delta")
            if "risk_delta" not in baseline or baseline["risk_delta"]>0:
                score.update(accepted=False,excluded="unverified-original-risk")
        if groups is not original_risk and score.get("accepted"):
            previous=compare(ref,program,worlds,tours,paths,group,schema,field,original_risk,calendar,until=price_until)
            score.update(rank_risk=previous.get("risk_delta"),rank_gain_s=previous.get("gain_s"))
            if "risk_delta" not in previous or previous["risk_delta"]>0:
                score.update(accepted=False,excluded="unresolved-rank-risk")
            elif previous["gain_s"]<=0.:
                score.update(accepted=False,excluded="adverse-rank-contrast")
        if phased and (perf_counter()>=price_until or score.get("excluded")=="calculation-limit"):
            score={"excluded":"quote-window-ended"}
        result["scores"][program.label]=score
        if score.get("accepted"):
            accepted.append(program)
    result.update(common_bounds=sorted(calendar.extrapolated),unobserved_risk=sorted(calendar.unobserved),
                  shot=calendar.shot,
                  later_outage_stress=max(calendar.risk_cache.values(),default=0.))
    if calendar.return_penalties:
        result.update(home_stress_s=calendar.return_penalties)
    if calendar.duos:
        result.update(terminal_pairs=[dict(first=a,last=b,minimum_s=g) for
                                      (a,b),g in calendar.duos.items()],changed_cells=calendar.quoted_cells)
    if not accepted:
        return finish("preserve")
    winner=min(accepted,key=lambda k:(-result["scores"][k.label]["gain_s"],len(k.visits),k.label))
    result.update(selected=winner.label,target=winner.visits[0],visits=winner.visits,
                  delayed=winner.later,proof=result["checks"][winner.label],return_order=winner.follow)
    return finish("paired-bound")

def request_envelope(statuses,H,repair_available,*,same=True):
    """Whole-execution bounds when the input service log is incomplete.

    A missing field is repairable only if no earlier repair spent the
    single allowance. Contradictory complete replies are not agreement.
    No unknown observation counts as a fast success.
    """
    if not statuses:
        return Price.unknown(H)
    errors=[v for v in statuses if v!="complete"]
    if any(k!="unresolved" for k in errors) or len(errors)>int(repair_available):
        return Price(H,H,1.,1.)
    if errors or not same:
        return Price.unknown(H)
    return Price(0.,H,0.,0.)


def width_risk(rows,frame,incumbent,options):
    """Charge adverse mass of a change in service shape before comparing time.

    Preserves layout weights, clock correlation and censored histories.
    This covers camera completeness only. A hidden visual error that all
    readings share remains for the independent task grader to detect.
    """
    samples=[]
    risks={}
    for row in rows:
        for j,e in enumerate(row["envelopes"]):
            single=e.get("single_status",["complete"]*len(e["single"]))
            together=e.get("group_status",["complete"])
            unknown=not e["matching"] and all(v=="complete" for v in single+together)
            prices={k:request_envelope(s,frame.seconds,frame.repair_available,same=not unknown)
                    for k,s in (("each",single),("together",together))}
            key=row["block"]+"-"+str(j)
            other="each" if incumbent=="together" else "together"
            risks[key]=prices[other].failure_high-prices[incumbent].failure_low
            samples.append(Sample(key,row["block"],max(sum(e["single"]),e["group"]),
                                  (),weight=1/len(row["envelopes"])))
    if not samples:
        return dict(supported=False,risk_delta=1.)
    groups=windows(samples,n=options["resamples"],minimum=options["min_rows"])
    values={k:sum(v.weight*risks[v.key] for v in g)/sum(v.weight for v in g) for k,g in groups.items()}
    return (dict(supported=True,risk_delta=max(values.values()),empirical=values["empirical"],
                 worst=max(values,key=values.get),pairs=len(samples))
            if values else dict(supported=False,risk_delta=1.))
