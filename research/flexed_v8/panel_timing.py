"""Pricing an optional first reading on a fully mandatory sweep (V8 IV and V).

Only typed, compact sensory requests enter this comparison. Both schedules
have one service, the same motion limits, and the same terminal evidence.
Neither controls a shutter, grants a permission, or supplies an observation.
"""
from dataclasses import replace
from time import perf_counter

from .conditional_choice import reserve, Calendar
from .experience import Sample, Price, choose, windows
from .dual_sensor import opposite


def group_kind(plan,schema):
    return schema.name(plan.order[0])


def comparison_series(plan,prior):
    """A narrower stream comparator must not change later action forecasts."""
    if "first_streams" in prior:
        record=prior["first_streams"]
        if record.get("order")!=tuple(plan.order):
            return ()
        return record["series"]
    return prior.get("stage_series",())


def checks(plan,schema,options,scope,frame,*,delayed=False):
    """A single named target can legally stop early. Never make four compulsory."""
    return (options.get("typed_camera") and scope.combine and plan.finish and not frame.pending
            and not plan.named and not plan.batch and not plan.priority and not plan.immediate_follow
            and len(plan.order)==4 and all(k.startswith("S") for k in plan.order)
            and set(plan.order)=={"S"+d[1:] for d in plan.follow}
            and (not plan.combine_follow or options.get("width_preference") and options.get("program_calendar")
                 and (plan.collective or delayed))
            and (plan.collective or scope.defer and plan.delay
                and not options.get("disable_defer"))
            and (plan.gated or "blocked" in dict(plan.filters)) and frame.at==plan.order[0])


def typed(s):
    """A feedback turn halfway through a series changes the service."""
    return s["scope"]=="instrument" and all(r["scope"]=="instrument" for r in s["observations"])


def historical_pairs(history,field,minimum,*,uniform=False):
    """Use every matched layout once. A failed alternative has adverse risk even
    when the reference has no complete timing. A lost reference never earns a
    speed advantage. A read of already-known facts is not a first query.
    """
    rows=[]
    missing=broken=inconsistent=unpaired=mixed=0
    full=set()
    grouped=set()
    for block in history:
        if block["field"]!=field:
            continue
        def eligible(s):
            return typed(s) if uniform else s["scope"]=="instrument"
        joint=[s for s in block["together"] if eligible(s)]
        separate=[s for s in block["each"] if eligible(s)]
        mixed+=sum(len({o["scope"] for o in s["observations"]})>1 for s in block["each"])
        if not joint:
            continue
        key=block["block"]
        if key in grouped:
            raise ValueError("Repeated layout in the measurement bank")
        grouped.add(key)
        inconsistent+=int(block["disagreement"])
        broken+=sum(s["status"]!="complete" for s in joint)
        if not separate:
            unpaired+=1
        for a in separate:
            for b in joint:
                if a["status"]!="complete":
                    missing+=1
                else:
                    full.add(key)
                rows.append((key,a,b,1./(len(separate)*len(joint))))
    report=dict(blocks=len(full),grouped_blocks=len(grouped),unpaired=unpaired,mixed=mixed,
                incomplete_reference=missing,unresolved_group=broken,mismatched=inconsistent,pairs=len(rows))
    if inconsistent or broken:
        return (),dict(report,reject="incompatible-or-incomplete-group")
    if len(full)<minimum:
        return (),dict(report,reject="insufficient-matched-layouts")
    return rows,report


def valid_shape(r,n,bound):
    return (r["status"]=="complete" and len(r["values"])==4 and
            len(r["duration"])==len(r["write_s"])==n and
            all(type(s) in (int,float) and type(t) in (int,float) and
                0<=s<t<=bound for t,s in zip(r["duration"],r["write_s"])))


def batch_overlap_bound(plan,schema,costs,opt,scope):
    """Upper cost of all physical work before the first full-row receipt.

    The entire mandatory survey is in flight. No S remains and there is
    no confirmed D yet. Enumerate prefixes with the most permissive
    capture set, including locally observable but not yet readable views.
    A motion shorter than the bound simply leaves the slot waiting.
    """
    if (not plan.advance or not scope.parallel or plan.collective or
            plan.gated and not getattr(schema,"precollect",False)):
        return 0.
    from .conditional_choice import candidates
    from .paired_choice import steps
    tours={plan.route({},w,False) for w in plan.active_bits({})}
    proposals=candidates(plan,plan.order,{},tours,set(plan.follow),plan.order[-1],False,(),opt)
    longest=0.
    for proposal in proposals:
        origin=plan.order[-1]
        span=0.
        for dest in proposal.visits:
            hops=steps(costs.goals,origin,dest)
            span+=(hops*opt["move_bound"]+opt["photo_bound"]+
                   (hops+2)*opt["check_bound"]+opt["compute_ms"]*.001)
            origin=dest
        longest=max(longest,span)
    return longest


def conditional_credit(delta,loss):
    """A shared failure caps BOTH programs. Never discount adverse time."""
    if not 0.<=loss<=1.:
        raise ValueError("Invalid shared continuation loss")
    return min(delta,delta*(1.-loss))


def separate(plan,frame,schema,costs,opt,scope):
    """Test splitting a GPT-proposed batch using the *same* instrument.

    Charge singles without any prospective overlap. Where a batch could
    move after submission, give it the entire *usable* window. Keep
    follow-up coverage, group membership and final primary pose equal.
    This estimate never turns a failed batch into a saving.
    """
    start=perf_counter()
    slack=opt["compute_ms"]*.001
    end=start+slack
    result=dict(preferred="together",selected="together",changed=False,estimator="reverse-phase")
    def done(why):
        result.update(why=why,compute_s=perf_counter()-start)
        if perf_counter()>=end:
            result.update(why="calculation-limit",selected="together",changed=False,set_deferred=False)
        return result
    separate_plan=replace(plan,batch=False)
    if (not plan.batch or not costs.shots or not checks(separate_plan,schema,opt,scope,frame,delayed=True)
            or not opt.get("require_write") or opt.get("disable_experience") or opt.get("disable_grouping")):
        return done("unchanged-primary-order")
    field=group_kind(plan,schema)
    series=comparison_series(plan,costs.prior)
    if opt.get("connection_history"):
        from .connection import condition
        series,signal=condition(series,field,costs,opt)
        result.update(signal)
    pairs,detail=historical_pairs(series,field,opt["min_rows"],uniform=True)
    result.update(detail)
    if not pairs:
        return done(detail["reject"])
    # Every signed result uses the exact same physical and reporting
    # obligations after the mandatory sweep. No early read is necessary.
    cal=Calendar(plan,schema,frame,costs,dict(opt,strict_tail_support=True,support_groups=True),0.)
    comparisons=[]
    exposure={}
    for w in plan.active_bits({}):
        pair=common_phase(separate_plan,plan,w,None)
        count=sum(w[k] for k in plan.order)
        exposure[count]=max(exposure.get(count,0.),cal.exposure_risk(pair[0][1:]))
        comparisons.append(pair)
    result["shared_tail_risk"]=exposure
    current=replace(frame,seconds=frame.seconds-slack)
    edges={}
    for i,label in enumerate(("reference","proof")):
        proof=reserve({pair[i] for pair in comparisons},current,costs.goals,opt,legs=edges,until=end)
        result[label]=proof
        if not proof["ok"]:
            return done("joint-limit")
    cover=batch_overlap_bound(plan,schema,costs,opt,scope)
    result.update(max_batch_overlap_s=cover,qualification="complete-matched-roles-only")
    sample=[]
    def optimistic(y):
        return max(y["write_s"][0],y["duration"][0]-cover)
    prices=[[],[]]
    represented=set()
    # Retain the slowest per-layout singleton time and most favorable
    # full-width latency even on layouts without a matched pair.
    for panel in series:
        if panel["field"]!=field:
            continue
        for i,kind in enumerate(("each","together")):
            values=[]
            for item in panel[kind]:
                if not typed(item):
                    continue
                if not valid_shape(item,4 if not i else 1,opt["service_bound"]):
                    return done("incomplete-role-timing")
                represented.add(releases(plan,schema,item["values"]))
                values.append(optimistic(item) if i else sum(item["duration"]))
            if values:
                prices[i].append(min(values) if i else max(values))
    if min(map(len,prices))<opt["min_rows"]:
        return done("insufficient-role-timing")
    for i,(k,x,y,w) in enumerate(pairs):
        if perf_counter()>=end:
            return done("calculation-limit")
        count=releases(plan,schema,x["values"])
        if count!=releases(plan,schema,y["values"]) or count not in exposure:
            return done("different-release")
        ref=optimistic(y)
        cand=sum(x["duration"])
        gain=conditional_credit(ref-cand,exposure[count])
        sample.append(Sample(str(i),k,max(cand,y["duration"][0]),(ref,ref-gain),weight=w))
    groups=windows(sample,n=opt["resamples"],minimum=opt["min_rows"])
    if not groups:
        return done("no-support")
    # A pessimistic transfer check. As the service sets are not paired,
    # they may veto a split but cannot provide its main evidence.
    ref=min(prices[1])
    gain=conditional_credit(ref-max(prices[0]),max(exposure.get(k,1.) for k in represented))
    groups["all-layouts"]=[Sample("broad","broad",0.,(ref,ref-gain))]
    def price(mode,row):
        t=row.outcome[int(mode=="each")]
        return Price(t,t)
    choice=choose("together",["each"],groups,price,margin=opt["margin"],overhead=slack)
    go=choice["selected"]=="each"
    result.update(selected=choice["selected"],scores=choice["scores"],changed=go,
                  set_deferred=go and not plan.collective,credited_full_batch_window=False)
    return done(choice["why"])


def pipeline_lower_bound(single,parallel):
    """Even an ideal stream of four needs four uploads and the last reply.

    A preceding response can overlap with the next flight. It cannot overlap
    a second upload in the sole service slot. Using the shortest residual
    gives the incumbent the benefit of any arrival order. No pre-write
    interval is counted as simultaneous flight.
    """
    times=single["duration"]
    if not parallel:
        return sum(times)
    up=single["write_s"]
    return sum(up)+min(t-u for t,u in zip(times,up))


def first_resources(plan,schema,scope,options):
    """An approval is an upper bound, not the set of active skills.

    Neither a later route choice nor the reply may enter this test. Keep
    optimistic movement credit when a future dispatch is still uncertain.
    """
    move=bool(scope.parallel and plan.advance)
    forward=move and not options.get("disable_forward",False)
    photo=(move and not options.get("disable_material") and not plan.collective and
            (not plan.gated or getattr(schema,"precollect",False)))
    return forward,bool(photo)


def direct_floor(sample):
    """A bound for an immediate inspection, not a claim of actual adoption.

    This is added to the estimated movement difference, so any change
    in the launch position of an unrelated trip also has to be priced.
    """
    if "direct_cap" in sample:
        return sample["direct_cap"]
    if "backup_credit" in sample:
        return sum(sample["duration"])-sample["backup_credit"]
    return sum(sample["write_s"] if sample.get("backup_only") else sample["duration"])


def photo_limits(plan,cal):
    """For each site give the incumbent its most favorable possible lead.

    Restrict to a single, atomic move from each survey. The immediate
    program either serves the corresponding detail then and there, or
    continues to the next survey (home after the very last survey).
    """
    poses=plan.order
    travel=[cal.move(s,opposite(s))+cal.shot for s in poses]
    unused=[max(0.,cal.move(s,nxt)-cal.move(opposite(s),nxt))
            for s,nxt in zip(poses,poses[1:]+("H",))]
    return tuple(travel),tuple(unused)


def upper_photo_credit(sample,count,limits):
    """Maximize credit over all placements of a historical release count.

    Starting with all unused views, each release contributes its extra
    credit. Taking the largest k differences equals exhaustive enumeration.
    A negative difference can be necessary if k sites must release.
    """
    yes,no=limits
    if (len(sample["duration"])!=len(yes) or len(sample["write_s"])!=len(yes)
            or len(no)!=len(yes) or type(count) is not int or not 0<=count<=len(yes)):
        raise ValueError("Missing placement or service history")
    delta=[]
    for t,u,c,n in zip(sample["duration"],sample["write_s"],yes,no):
        if not (0<=u<=t and 0<=n and 0<=c):
            raise ValueError("Negative leg or residual")
        delta.append(min(t-u,c)-n)
    return sum(no)+sum(sorted(delta,reverse=True)[:count])


def photo_sample(sample,plan,schema,opt,limits):
    if limits is None or not valid_shape(sample,len(plan.order),opt["service_bound"]):
        return dict(sample,backup_only=True)
    if not typed(sample):
        return dict(sample,backup_only=True)
    k=releases(plan,schema,sample["values"])
    return dict(sample,backup_credit=upper_photo_credit(sample,k,limits))


def direct_sample(sample,plan,schema,opt,limits=None):
    """Do not transfer primary-service time across an intervening decision.

    A complete continuous trace does not supply clocks for the missing
    calls of an interleaved program. Give those calls zero latency *and*
    zero usable wait in the reference lower bound, without deleting the
    original trace from the continuous comparator or the risk ledger.
    """
    if (plan.collective or not valid_shape(sample,len(plan.order),opt["service_bound"])
            or not typed(sample)):
        return sample
    xs=sample["values"]
    if plan.gated:
        if not all(schema.valid(schema.first,v) for v in xs):
            raise ValueError("Unknown primary measurement")
        hits=[schema.matches(v) for v in xs]
    else:
        test=dict(plan.filters).get("blocked")
        if type(test) is not bool or any(type(v) is not bool for v in xs):
            raise ValueError("Unsupported Boolean dependency")
        hits=[v is test for v in xs]
    if not any(hits[:-1]):
        return sample
    n=hits.index(True)+1
    def retained(times):
        return tuple(t if j<n else 0. for j,t in enumerate(times))
    small=dict(sample,duration=retained(sample["duration"]),write_s=retained(sample["write_s"]))
    if "backup_credit" in small:
        if limits is None:
            raise ValueError("Missing travel bounds")
        small["backup_credit"]=upper_photo_credit(small,sum(hits),limits)
    return dict(sample,direct_cap=direct_floor(small),direct_prefix=n)


def releases(plan,schema,values):
    if plan.gated:
        if not all(schema.valid(schema.first,v) for v in values):
            raise ValueError("Foreign data type")
        return len(schema.released(plan.order,dict(zip(plan.order,values))))
    if not all(type(v) is bool for v in values):
        raise ValueError("Ambiguous survey field")
    return sum(v is dict(plan.filters)["blocked"] for v in values)


def movement(cal,program):
    location=cal.frame.at
    total=0.
    for batch in program:
        for site in batch:
            total+=cal.move(location,site)+cal.shot
            location=site
    return total+cal.move(location,"H")


def service_span(sample,legs):
    """Exposed time of a fixed stream. Only a committed next leg can overlap.

    No movement before the write, no D job inferred from an unseen reply.
    The last reply blocks until delivery. Camera and leg finish in sequence.
    """
    if len(legs)+1!=len(sample["duration"]):
        raise ValueError("Changed service width")
    return sum(sample["duration"])-sum(min(t-u,dt) for t,u,dt in
                              zip(sample["duration"],sample["write_s"],legs))


def policies(original,sweep,other,cal,world,*,delayed=False):
    """The unamended direct continuation and a predeclared deferred stream.

    The former waits at each point before relying on the new answer. The
    latter goes to each remaining mandatory front during its predecessor's
    request. A separately reserved last visit may also strengthen this
    reference. No policy inherits overlap from another policy. Actual subsequent
    intervention on the last reply needs a separate, live certificate.
    """
    proposed,stream=common_phase(sweep,other,world,cal)
    direct=original.route({},world,delayed)
    if sorted(direct)!=sorted(stream):
        raise ValueError("Changed task obligations")
    extra=movement(cal,direct)-movement(cal,proposed)
    return extra,cal.exposure_risk(proposed[1:])


def difference(x,y,legs,extra,loss):
    """Signed finish-time advantage against BOTH feasible continuations.

    Common detail service (one slot, same role, same job count, no
    speculative action in that suffix) cancels under the stationary clock
    model. No positive saving for a failed common suffix. This is a
    sensitivity estimate, not a claim of identical future replies.
    """
    group=sum(y["duration"])
    direct=direct_floor(x)+extra-group
    span=service_span(x,legs)
    credit=x.get("last_forward_s",0.)
    if credit and not 0<=credit<=x["duration"][-1]-x["write_s"][-1]:
        raise ValueError("Last-visit credit exceeds the written service")
    stream=span-credit-group
    delta=min(direct,stream)
    if x.get("status")=="reference-bound":
        # The intervention cannot claim that the broken comparator
        # would really have succeeded, nor profit from its recovery.
        delta=min(0.,delta)
    return conditional_credit(delta,loss),stream


def same_release_stress(sides,plan,schema,legs,adjustments):
    """Postulate the same number of follow-ups on both sides of each pair.

    Match both empirical count distributions, giving each layout one
    vote per reader. Cross only the *times* within the same release count.
    Take the worse of the two mixtures. A missing counterpart is not a
    negative answer. Even an unobserved count retains its feasibility
    proof, and a timed-out reference can provide no gain.
    """
    from collections import defaultdict
    def unpack(blocks):
        data=defaultdict(list)
        for block,samples in blocks.items():
            for item in samples:
                count=None if item is None else releases(plan,schema,item["values"])
                data[count].append((item,1./(len(samples)*len(blocks))))
        return data
    a,b=map(unpack,sides)
    if not a or not b or set(a)-{None}!=set(b) or None in b or not set(b)<=set(adjustments):
        return [],dict(reject="unmatched-release-count")
    ga=gb=0.
    by_count={}
    for k in sorted(b):
        extra,loss=adjustments[k]
        ma=sum(w for x,w in a[k])
        mb=sum(w for y,w in b[k])
        value=sum(wa*wb*difference(x,y,legs,extra,loss)[0]
                  for x,wa in a[k] for y,wb in b[k])/(ma*mb)
        ga+=ma*value
        gb+=mb*value
        by_count[k]=dict(each_mass=ma,joint_mass=mb,loss=loss,gain_s=value)
    low=min(ga,gb)
    return [Sample("aligned","aligned",0.,(low,))],dict(
        common_release=by_count,timeout_mass=sum(w for _,w in a.get(None,())),
        marginals_s=(ga,gb),aligned_s=low)


def transport_window(history,field,plan,schema,legs,adjustments,opt):
    """Independent marginal timing stress, including unmatched layouts.

    Only primary instrument timings are transferred here. No unpaired
    answer becomes a paired observation. Use the least favorable placement
    for each count and the worst exposure risk. If only one reading shape
    has ever released follow-ups for a local predicate, the missing stratum
    matters and the comparison is declined. A whole-row barrier admits no
    earlier details, so its service comparison does not need such a stratum.
    """
    from collections import defaultdict
    sides=[defaultdict(list),defaultdict(list)]
    signs=[set(),set()]
    witnessed=[]
    clean=set()
    for row in history:
        if row["field"]!=field:
            continue
        for i,kind in enumerate(("each","together")):
            for number,s in enumerate(row[kind]):
                if not typed(s):
                    continue
                if i==0 and s["status"]=="timeout":
                    sides[i][row["block"]].append(None)
                    continue
                if not valid_shape(s,1 if i else 4,opt["service_bound"]):
                    if i or not opt.get("reference_stress"):
                        return [],{"reject":"incomplete-transport-support"}
                    from .repaired_reference import bound
                    limited=bound(row,number,schema,plan,opt["service_bound"])
                    if limited is None:
                        return [],{"reject":"incomplete-transport-support"}
                    witnessed.append((row["block"],limited))
                    continue
                count=releases(plan,schema,s["values"])
                if count not in adjustments:
                    return [],{"reject":"invalid-trigger-count"}
                if i==0:
                    clean.add(row["block"])
                signs[i].add(bool(count))
                sides[i][row["block"]].append(s)
    singles,groups=sides
    detail=dict(transfer_layouts=[len(singles),len(groups)],release_support=[sorted(x) for x in signs])
    if witnessed:
        # The same layout must have an independent *identical* complete
        # measurement. A comparable release count somewhere else is weak.
        if (len(clean)<opt["min_rows"] or
                any(block not in clean or not all(tuple(v["values"])==r["values"]
                     for v in singles[block] if v is not None)
                    for block,r in witnessed)):
            return [],dict(detail,reject="incomplete-transport-support")
    if (min(len(singles),len(groups))<opt["min_rows"] or
            not plan.collective and signs[0]!=signs[1]):
        return [],dict(detail,reject="unmatched-trigger-stratum")
    clean_view=stress_prices(sides,plan,schema,legs,adjustments,opt,dict(detail))
    if not witnessed or not clean_view[0]:
        return clean_view
    for block,row in witnessed:
        singles[block].append(row)
    combined=stress_prices(sides,plan,schema,legs,adjustments,opt,dict(detail))
    if not combined[0]:
        return combined
    # Adding zeros can dilute *negative* within-layout means. Preserve the
    # original adverse comparison as a separate veto, not just clip a row.
    def avg(samples):
        return sum(x.weight*x.outcome[0] for x in samples)/sum(x.weight for x in samples)
    a,b=avg(clean_view[0]),avg(combined[0])
    samples,details=clean_view if a<=b else combined
    details.update(clean_stress_s=a,augmented_stress_s=b,recovered_references=len(witnessed),
                   recovery_charge_s=sum(v["recovered_s"] for _,v in witnessed))
    if "cross_count_stress_s" in details:
        details["cross_count_stress_s"]=min(v["cross_count_stress_s"]
                                             for _,v in (clean_view,combined))
    return samples,details


def stress_prices(sides,plan,schema,legs,adjustments,opt,detail):
    singles,groups=sides
    # Integrate over actual, distinct clocks. Include undelivered references
    # at zero saving. A new timeout in a group would already have vetoed it.
    values=[]
    extra=min(k for k,_ in adjustments.values())
    loss=max(r for _,r in adjustments.values())
    for block,group in groups.items():
        for i,y in enumerate(group):
            d=0.
            for seq in singles.values():
                d+=sum(difference(x,y,legs,extra,loss)[0] for x in seq if x is not None)/len(seq)
            values.append(Sample("broad-%s-%d"%(block,i),block,sum(y["duration"]),
                                 (d/len(singles),),weight=1./len(group)))
    if opt.get("count_matched_tail"):
        detail["cross_count_stress_s"]=sum(r.weight*r.outcome[0] for r in values)/len(groups)
        aligned,evidence=same_release_stress(sides,plan,schema,legs,adjustments)
        if not aligned:
            # If only one reader has seen some release counts, this
            # diagnostic is unavailable. It never erases primary errors.
            if opt.get("worst_tail_fallback") and evidence["reject"]=="unmatched-release-count":
                # Preserve the earlier, more adverse comparison across
                # *all* possible counts. Require a priced paired primary
                # experiment before invoking either sensitivity. This
                # option cannot override the failure or missing-role veto.
                return values,dict(detail,wide_fallback=evidence["reject"])
            return [],dict(detail,**evidence)
        return aligned,dict(detail,**evidence)
    return values,detail


def common_phase(plan,other,world,cal):
    """Establish a common end of the main sweep for the pipelined comparator.

    Both alternatives have all four native primary observations, no queued
    questions, identical following jobs, camera endpoint, and a jointly
    certified path to home. They have different paid request counts. The
    caller must reserve both, and include common-tail failure stress.
    """
    batch=other.route({},world,False)
    stream=plan.route({},world,True)
    first=tuple((s,) for s in plan.order)
    continuation=first+batch[1:]
    if (batch[0]!=plan.order or stream!=continuation or not plan.finish
            or plan.epoch!=other.epoch or plan.follow!=other.follow):
        raise ValueError("Unmatched continuation")
    return batch,stream


def direct_effect(plan,other,cal,world,parallel):
    """Extra motion when every newly admitted detail is checked immediately.

    Give this program the full possible transfer into a subsequent front
    during each detail read. Primary overlap is already maximally credited
    by the stream bound. A final return cannot precede the last receipt.
    """
    proposed,stream=common_phase(plan,other,world,cal)
    direct=plan.route({},world,False)
    if sorted(direct)!=sorted(stream):
        raise ValueError("Changed task obligations")
    common=proposed[1:]
    loss=cal.exposure_risk(common)
    if direct==stream:
        return 0.,loss
    advantage=movement(cal,direct)-movement(cal,proposed)
    if parallel:
        for current,nxt in zip(direct,direct[1:]):
            if current[0] in plan.follow:
                advantage-=cal.move(current[-1],nxt[0])+cal.shot
    return min(advantage,0.),loss


def order_for_both(plan,cal,worlds,work,edges,until):
    """Consider the same return sweep for the two first-read programs.

    Require serial motion dominance for *every* admissible release set,
    including unobserved sets and ties. Nothing here predicts the release
    set. The optional order only takes effect if grouping also wins.
    """
    opt=cal.options
    if (not plan.follow_open or not plan.delay or opt.get("disable_defer") or plan.combine_follow
            or not opt.get("return_sweep") or not opt.get("frame_rejoin")):
        return plan,{}
    opposite_order=tuple(opposite(k) for k in reversed(plan.order))
    if opposite_order==plan.follow:
        return plan,{}
    alt=replace(plan,follow=opposite_order)
    diffs=[]
    for w in worlds:
        left,right=plan.route({},w,True),alt.route({},w,True)
        if sorted(left)!=sorted(right):
            raise ValueError("Changed return obligations")
        diffs.append(movement(cal,left)-movement(cal,right))
        if perf_counter()>=until:
            return plan,{}
    if min(diffs)<-1.e-8 or max(diffs)<=opt["margin"]:
        return plan,dict(dominates=False,min_s=min(diffs))
    proof=reserve({alt.route({},w,True) for w in worlds},work,cal.costs.goals,opt,legs=edges,until=until)
    return (alt if proof["ok"] else plan),dict(dominates=True,branches=len(diffs),
                                               min_s=min(diffs),max_s=max(diffs),proof=proof)


def assess(plan,frame,schema,costs,opt,scope,*,delayed=False):
    """Compare two complete schedules from one state; prices are empirical."""
    start=perf_counter()
    limit=start+opt["compute_ms"]*.001
    verdict=dict(selected="each",preferred="each",changed=False,estimator="matched-phase")
    def finish(why):
        verdict.update(why=why,compute_s=perf_counter()-start)
        if perf_counter()>=limit:
            verdict.update(why="calculation-limit",selected="each",changed=False)
        return verdict
    if not checks(plan,schema,opt,scope,frame,delayed=delayed) or not costs.shots:
        return finish("unchanged-primary-order")
    uniform=opt.get("program_calendar",False)
    series=comparison_series(plan,costs.prior)
    field=group_kind(plan,schema)
    if opt.get("connection_history"):
        from .connection import condition
        series,signal=condition(series,field,costs,opt)
        verdict.update(signal)
    forward,photo=first_resources(plan,schema,scope,opt)
    backup=photo and not forward
    verdict.update(forward_possible=forward,backup_stress=backup)
    rows,info=historical_pairs(series,field,opt["min_rows"],uniform=uniform)
    if uniform:
        verdict.update(estimator="fixed-continuations")
    verdict.update(info)
    if not rows:
        return finish(info["reject"])
    worlds=list(plan.active_bits({}))
    work=replace(frame,seconds=frame.seconds-opt["compute_ms"]*.001)
    edges={}
    pricing=(dict(opt,strict_tail_support=True,support_groups=True)
             if opt.get("count_matched_tail") else opt)
    cal=Calendar(plan,schema,frame,costs,pricing,0.)
    shift=(uniform and not delayed and not plan.collective and opt.get("matched_direct_prefix"))
    if backup or shift:
        # Unknown movements retain the earlier full-wait comparator.
        # Neither candidate borrows this hypothetical overlap as an action.
        available=(uniform and not delayed and not opt.get("all_backup_time") and
                   not plan.combine_follow and not plan.priority and not plan.immediate_follow)
        limits=photo_limits(plan,cal) if backup and available else None
        verdict["backup_limits"]=limits
        def update(x):
            if backup:
                x=photo_sample(x,plan,schema,opt,limits)
            return direct_sample(x,plan,schema,opt,limits) if shift else x
        series=[dict(v,each=[update(x) for x in v["each"]]) if v["field"]==field
                else v for v in series]
        rows=[(block,update(x),y,weight) for block,x,y,weight in rows]
        if shift:
            verdict["direct_prefixes"]=[x.get("direct_prefix",len(plan.order)) for _,x,_,_ in rows
                                         if x["status"]=="complete"]
    sweep,change=order_for_both(plan,cal,worlds,work,edges,limit)
    alt=replace(sweep,batch=True)
    if change:
        verdict.update(sweep_check=change)
    routes=[{p.route({},w,delayed) for w in worlds} for p,delayed in
            ((plan,delayed),(sweep,True),(alt,False))]
    guards=[reserve(group,work,costs.goals,opt,legs=edges,until=limit) for group in routes]
    verdict.update(reference=guards[0],stream=guards[1],proof=guards[2])
    if not all(g["ok"] for g in guards):
        return finish("joint-limit")
    if (uniform and forward and opt.get("last_primary_visit")
            and not costs.prior.get("camera_shapes",{}).get(field)):
        from .last_primary import programs,priced
        try:
            look,audit=programs(plan,sweep,work,cal,scope,limit)
        except TimeoutError:
            return finish("calculation-limit")
        verdict["last_primary"]=audit
        if look:
            def extra_leg(x):
                return priced(x,look,plan,schema,opt)
            series=[dict(v,each=[extra_leg(x) for x in v["each"]])
                     if v["field"]==field else v for v in series]
            rows=[(block,extra_leg(x),y,w) for block,x,y,w in rows]
            credit=[x.get("last_forward_s",0.) for _,x,y,w in rows]
            audit.update(priced=sum(value>0 for value in credit),peak_s=max(credit,default=0.))
    # Exact same reference order and a second, immediate check program.
    # Count (not identity) is observed in a past layout. Use the least
    # favorable comparison over all placements of that count.
    costs_by_count={}
    for world in worlds:
        if perf_counter()>=limit:
            return finish("calculation-limit")
        n=sum(world[k] for k in plan.order)
        delta,loss=(policies(plan,sweep,alt,cal,world,delayed=delayed) if uniform else
                    direct_effect(sweep,alt,cal,world,forward))
        old=costs_by_count.get(n,(delta,0.))
        costs_by_count[n]=min(delta,old[0]),max(loss,old[1])
    legs=tuple(cal.move(a,b)+cal.shot if forward else 0.
               for a,b in zip(plan.order,plan.order[1:]))
    verdict["front_legs"]=legs
    wider=[]
    if uniform:
        wider,extra=transport_window(series,field,plan,schema,legs,costs_by_count,opt)
        verdict.update(extra)
        if not wider:
            return finish(extra["reject"])
    values=[]
    for i,(block,x,y,weight) in enumerate(rows):
        if not valid_shape(y,1,opt["service_bound"]):
            return finish("unknown-group-timing")
        if x["status"]!="complete":
            if x["status"]!="timeout":
                return finish("unobserved-reference-continuation")
            # Strict timeout costs H. Give the candidate that same loss
            # in this matched cell. No benefit for a failed reference.
            gain=bound=0.
        else:
            if not valid_shape(x,4,opt["service_bound"]):
                return finish("unknown-single-timing")
            count=releases(plan,schema,y["values"])
            if count!=releases(plan,schema,x["values"]) or count not in costs_by_count:
                return finish("different-release")
            adj,loss=costs_by_count[count]
            if uniform:
                gain,bound=difference(x,y,legs,adj,loss)
            else:
                bound=min(pipeline_lower_bound(x,forward),direct_floor(x))-y["duration"][0]
                gain=bound+adj
                gain=min(gain,gain*(1.-loss))
        values.append(Sample(str(i),block,max(sum(x["duration"]),sum(y["duration"])),(gain,bound),
                             weight=weight))
    groups=windows(values,n=opt["resamples"],minimum=opt["min_rows"])
    if opt.get("order_safe"):
        from .experience import layout_stress
        check=perf_counter()
        groups["orbit"]=layout_stress(groups)
        verdict["layout_stress_s"]=perf_counter()-check
    if wider:
        groups["all-layouts"]=wider
        verdict["transport_s"]=sum(v.outcome[0]*v.weight for v in wider)/sum(v.weight for v in wider)
    def score(mode,s):
        gain=s.outcome[0]
        base=abs(gain)
        return Price(base,base) if mode=="each" else Price(base-gain,base-gain)
    def avg(idx):
        return sum(s.weight*s.outcome[idx] for s in values)/sum(s.weight for s in values)
    result=choose("each",("together",),groups,score,margin=opt["margin"],
                  overhead=opt["compute_ms"]*.001)
    verdict.update(scores=result["scores"],changed=result["selected"]!="each",selected=result["selected"],
                   estimate_s=avg(0),pipeline_only_s=avg(1),by_released=costs_by_count)
    if verdict["changed"] and sweep.follow!=plan.follow:
        verdict.update(return_order=sweep.follow)
    return finish(result["why"])
