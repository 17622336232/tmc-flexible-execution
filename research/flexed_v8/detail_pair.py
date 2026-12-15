"""Two separately authorized close-up fields, each bound to its own exposure."""
from math import isfinite

from .arrival import matches
from .mobile import shell


NOTICE="""
pending_details 里有两个仍欠的设备编号，两台的正面均已返回裂纹肯定判断。两张近拍都在各自获准后取得。
请只读取这两个 ASSET ID。每项各写一条 records，object_id 是对应的 S 工位，facts 只含 asset_id，
evidence_image_id 必须分别对应自己的 D 近拍。读不清就保留未决，不猜编号。末张照片是当前位置。
按剩余任务给出正常 action，保留所有此前记录。若两项均完成且没有其他欠项，可直接决定返回 H。
"""


def bundle(data,first,second,geometry,order,remaining,released,elapsed,anchor,*,schema=None):
    """Called before asking. No object labels, answer times or later history."""
    scene=data["scene_conditions"]
    goals=scene["service_poses"]
    scope={k for k in goals if k.startswith("S")}
    one,two=first["key"],second["key"]
    if (scene.get("dynamic") is not False or not scene.get("state_version")
            or not isfinite(elapsed) or elapsed<0 or set(order)!=scope or len(order)!=len(scope)
            or one==two or not all(k.startswith("D") and k in remaining for k in (one,two))
            or any(not k.startswith("D") for k in remaining)
            or first["received"]>=second["camera_begin"] or first["ros_stamp"]>=second["ros_stamp"]
            or len({anchor["image_id"],first["image_id"],second["image_id"]})!=3
            or data.get("pending_surveys") or data.get("pending_recheck")
            or data["current_image_id"]!=first["image_id"]
            or data["geometry"]["station"]!=one or geometry["station"]!=two
            or not matches(geometry,goals[two]) or not matches(data["geometry"],goals[one])
            or not matches(anchor,goals["H"])):
        raise ValueError("No released pair at the observed poses")
    entries=data["records"]
    for photo in (first,second):
        k=photo["key"]
        source=shell(k)
        rows=[r.get("facts",{}) for r in entries if r.get("object_id")==source]
        if schema:
            # Bind both releases to full raw field values. False and zero
            # are real observations, not missing or unsuccessful responses.
            supported=(bool(rows) and all(set(row)=={schema.first} and schema.matches(row[schema.first])
                         for row in rows) and not any(e.get("object_id")==k for e in entries))
        else:
            supported=any(row.get("cracked") is True for row in rows) and not any(
                "asset_id" in row or ("cracked" in row and row["cracked"] is not True) for row in rows)
        if (source not in scope or source not in released or not isfinite(released[source])
                or released[source]>photo["camera_begin"] or photo["received"]<photo["camera_begin"]
                or photo["epoch"]!=scene["state_version"] or not photo["sha256"]
                or photo["ros_stamp"]<=photo["after"] or not matches(photo,goals[k])
                or not supported):
            raise ValueError("Unreleased, stale, conflicting or already judged detail")
    def view(p):
        return dict(image_id=p["image_id"],position=p["position"],yaw=p["yaw"],capture_ros=p["ros_stamp"])
    clock=data["execution_clock"]
    if clock["remaining_seconds"]<=elapsed:
        raise ValueError("Mission clock expired")
    update=dict(elapsed_seconds=clock["elapsed_seconds"]+elapsed,remaining_seconds=clock["remaining_seconds"]-elapsed)
    ask=[dict(station=p["key"],object_id=shell(p["key"]),field="asset_id",image_id=p["image_id"])
         for p in (first,second)]
    status=dict(ok=True,note="已获准的两台近拍均已完成，编号尚未判读。",
                station=two,position=second["position"],yaw=second["yaw"])
    return dict(data,geometry=geometry,execution_clock=update,last_tool_feedback=status,
                current_image_id=second["image_id"],view_history=(data["view_history"]+[view(second)])[-80:],
                recent_images=[anchor,view(first)],pending_details=ask)
def route(state):
    """Use the reached pose and the remaining order in this controller offer."""
    if (not state.shutter or not state.order or len(state.order)!=len(set(state.order))
            or any(type(state.facts.get(site)) is not bool for site in state.order)
            or any("D"+site[1:] in state.facts and state.facts[site] is not True for site in state.order)):
        return ()
    left=tuple(state.work())
    if (len(left)<2 or len(left)>6 or state.at!=left[0] or
            any(not k.startswith("D") or state.facts.get(shell(k)) is not True for k in left)):
        return ()
    return left


def layouts(stops):
    """Contiguous partitions preserve every physical obligation and its order."""
    if not stops:
        yield ()
    for size in (1,2):
        if size<=len(stops):
            for tail in layouts(stops[size:]):
                yield (tuple(stops[:size]),)+tail


def witness(s,groups,opt,misses=3,*,partner=None):
    """Joint reserve for one to three missed fields, in either repair order.

    The vehicle has reached the second member. Each omission can cost a
    leg back to its partner. Preserve the actual final pose, including a
    controller's choice to repair the first member when both are absent.
    """
    from itertools import product
    from .inbound import hops
    valid=route(s)
    if partner is not None:
        # Only exchange the partner of the actual first exposure.
        # Real authorization and admission are checked by the actuator.
        if partner not in valid[2:] or not groups or tuple(groups[0])!=(s.at,partner):
            return dict(ok=False,why="invalid-partner")
        valid=(s.at,partner)+tuple(k for k in valid[1:] if k!=partner)
    if (not valid or not groups or any(len(g) not in (1,2) for g in groups)
            or tuple(x for group in groups for x in group)!=valid or type(misses) is not int
            or not 0<=misses<=3 or any(not isfinite(x) or x<0 for x in (s.sends,s.remaining,s.motion_left))):
        return dict(ok=False,why="unreleased")
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    n=len(groups)+misses+1
    # All readings are serial in this completion witness. Reacquiring
    # at the current pose still occupies the camera, a call and a check.
    frames=len(valid)-1+misses+1
    legs=[]
    pairs=[i for i,group in enumerate(groups) if len(group)==2]
    for pattern in product(range(misses+1),repeat=len(pairs)):
        if sum(pattern)>misses:
            continue
        returns=dict(zip(pairs,pattern))
        where=valid[0]
        count=0
        for i,group in enumerate(groups):
            for site in group:
                count+=hops(where,site)
                where=site
            # Alternating members maximizes the moves for this many
            # omitted fields. Zero moves covers repeated local repairs.
            for j in range(returns.get(i,0)):
                target=group[j%2]
                count+=hops(where,target)
                where=target
        legs.append(count)
    t=max(legs)*(m+c)+frames*(p+c)+n*(a+c)+h+2*c
    motion=max(legs)*m+h
    reason=("requests" if n>s.sends else "time" if t>=s.remaining else
            "motion" if motion>=s.motion_left else "covered")
    return dict(ok=reason=="covered",why=reason,seconds=t,motion=motion,sends=n,
                branches=len(legs),legs=max(legs),extra_confirmation=True,
                miss_allowance=misses,packets=[list(v) for v in groups])


def live_support(history,minimum,*,first_images=3):
    """Descriptive paired loss stress for terminal reads in ordinary layouts.

    Classify by the question form and information known at issue. Do not
    mix static-photo accuracy checks into the denominator for live losses.
    Unmatched histories still contribute to the audit and timing guard.
    """
    from collections import Counter,defaultdict
    from statistics import mean
    live=history.get("online_pair_trials")
    if live is None:
        return None  # historical estimator before this field was registered
    groups=[defaultdict(list),defaultdict(list)]
    observed=defaultdict(list)
    census=[]
    seen=set()
    unknown=False
    for arm,rows in enumerate((history.get("read_pairs",()),live)):
        totals=Counter()
        for x in rows:
            idx=x["layout"],x["block"],x["call"]
            if idx in seen or not x["layout"]:
                raise ValueError("Duplicated online pair or missing layout")
            seen.add(idx)
            if arm and type(x.get("terminal")) is not bool:
                raise ValueError("Unknown service phase")
            if arm and not x["terminal"]:
                totals["other_phase"]+=1
                continue
            if (arm and x["images"]!=3 or not arm and
                    (not x["images"] or x["images"][0]!=first_images or any(n not in (3,4) for n in x["images"]))):
                totals["other_inputs"]+=1
                continue
            key=x.get("status","unknown")
            totals[key]+=1
            if key not in ("complete","network_error","timeout"):
                unknown=True
                continue
            complete=key=="complete"
            groups[arm][x["layout"]].append(int(not complete))
            if arm:
                d=x["duration"]
                if type(d) not in (float,int) or not isfinite(d) or not 0<d<=48:
                    raise ValueError("Unverified charged interval")
                if complete:
                    observed[x["layout"]].append(d)
        census.append(dict(totals))
    shared=sorted(set(groups[0])&set(groups[1]))
    effects=[mean(groups[1][g])-mean(groups[0][g]) for g in shared]
    diffs=[mean(effects)] if effects else []
    if len(effects)>1:
        diffs.extend((sum(effects)-e)/(len(effects)-1) for e in effects)
    slowest=max((t for observed_group in observed.values() for t in observed_group),default=None)
    # Count a layout toward the minimum only if each form actually
    # produced a usable clock. The interruptions stay in the denominator.
    usable=[g for g in shared if g in observed and 0 in groups[0][g]]
    successful=[mean(t) for t in observed.values()]
    upper=max(successful) if successful else None
    if len(successful)>1:
        upper=(sum(successful)-min(successful))/(len(successful)-1)
    clocks=[dict(layout=k,single_attempts=len(groups[0][k]),pair_attempts=len(groups[1][k]),
                 single_interruptions=sum(groups[0][k]),pair_interruptions=sum(groups[1][k])) for k in shared]
    # The difference includes a service burst scenario. It is not a
    # causal error-rate estimate or an upper confidence limit.
    supported=bool(len(usable)>=max(2,minimum) and not unknown)
    return dict(comparable=len(shared),with_both_clocks=len(usable),supported=supported,layouts=clocks,
          single=census[0],joint=census[1],incomplete_or_unbound=unknown,
          observed_difference=diffs[0] if diffs else None,
          excess_stress=max([0.]+diffs) if diffs else None,
          completed_upper_s=upper,max_complete_s=slowest)


def timing(s,costs,opt,*,via=None):
    """Counterfactual from this D exposure to the same return boundary.

    Whole two-question clocks are used together. Give the single reader
    all of the overlap with the already required next flight. We cannot
    assume a reduction in outages from making fewer calls.
    """
    from collections import defaultdict
    from statistics import median,mean
    left=route(s)
    if len(left)!=2:
        # Only final two-ID responses are calibrated. No extrapolation to a
        # nonterminal pair, even if the slot account would be attractive.
        return dict(reason="no-nonterminal-price")
    pairs=costs.prior.get("released_detail_pairs",[])
    minimum=opt["min_rows"]
    if (len(pairs)<minimum or len({r["group"] for r in pairs})!=len(pairs)
            or any(not r["ok"] or not isfinite(r["duration"]) or r["duration"]<=0 for r in pairs)):
        return dict(reason="no-quality-support")
    # A changed condition, failed transport or missing answer is never
    # treated as a favorable short observation.
    width=s.images if opt.get("match_image_width") else 3
    if width not in (3,4):
        return dict(reason="unknown-single-context")
    live=live_support(costs.prior,minimum,first_images=width)
    clocks=defaultdict(list)
    for row in (() if live else costs.prior.get("mobile",[])):
        if row["role"]=="D" and not row["block"].endswith("/original"):
            clocks[row["block"]].append(row)
    groups=defaultdict(list)
    failed=0
    # New histories identify the two released obligations at dispatch.
    # Reading twice somewhere in a trip is insufficient to establish this.
    if live:
        from .clock_support import checked
        if not checked(costs.prior,s.order,opt,allow_four=bool(opt.get("match_image_width"))):
            return dict(reason="unverified-live-inputs",live_comparison=live)
        for row in costs.prior["read_pairs"]:
            if row["images"][0]!=s.images:
                continue
            if row["status"]=="complete":
                groups[row["layout"]].append(tuple(row["times"]))
            else:
                failed+=1
    for name,rows in clocks.items():
        if any(r["status"] not in ("complete","network_error","timeout") for r in rows):
            return dict(reason="unknown-detail-outcome")
        if any(r["status"]!="complete" for r in rows):
            failed+=1
            continue
        if (len(rows)!=2 or rows[0]["n"]!=s.images or rows[1]["n"] not in (3,4)
                or not all(isfinite(r["duration"]) and r["duration"]>0 for r in rows)):
            continue
        groups[name.split("/")[0]].append(tuple(r["duration"] for r in rows))
    if len(groups)<minimum:
        return dict(reason="no-ordinary-support")
    shot=median(costs.shots)
    # A via is the only action currently releasable while awaiting
    # the first ID. A direct advance also commits the destination shot.
    body=costs.travel(left[0],via) if via else costs.travel(*left)+shot
    if not isfinite(body) or body<=0:
        return dict(reason="unknown-travel")
    original=[]
    for block in groups.values():
        original.append(mean(max(0.,x-body)+y for x,y in block))
    merged=[row["duration"] for row in pairs]
    def leave_one(values):
        return [mean(values)]+[(sum(values)-x)/(len(values)-1) for x in values]
    floors=leave_one(original)
    # Earlier receipts can make single reads cheaper. Use only observations
    # already received, and the same-role median for shrinkage.
    seen=[t for k,t in costs.feedback if k.startswith("D")]
    samples=[v for group in groups.values() for item in group for v in item]
    local=(3*median(samples)+sum(seen))/(3+len(seen))
    floors.append(max(0.,local-body)+local)
    low=min(floors)
    high=max(leave_one(merged))
    slow_clock=max(merged)
    if live:
        # Keep clocks separate. A failed send has a cost in the loss
        # stress, and can never improve an estimated successful duration.
        high=max(high,live["completed_upper_s"] or 0.)
        slow_clock=max(slow_clock,live["max_complete_s"] or 0.)
    per_group=failed/(failed+sum(map(len,groups.values())))
    shock=max(per_group,costs.prior.get("entry_outage",0.))
    fee=opt["compute_ms"]/1000.
    average=(1-shock)*(low-high)-fee
    slow=(1-shock)*(low-slow_clock)-fee
    # A mean with one group removed can hide a damaging but already
    # observed delay. Require the choice to survive that complete request,
    # even if the predicted average is shorter. No quantile guarantee.
    robust=bool(opt.get("detail_latency_stress"))
    timing_gain=min(average,slow) if robust else average
    evidence=not live or live["supported"]
    risk=0. if not live else live["excess_stress"]
    net=timing_gain-risk*s.remaining if evidence else None
    return dict(reason="matched" if evidence else "insufficient-live-support",gain_s=net,risk_delta=risk,
                live_comparison=live,timing_gain_s=timing_gain,
                mean_gain_s=average,max_observed_s=slow_clock,stress_required=robust,
                ordinary_floor_s=low,paired_upper_s=high,body_s=body,shared_outage=shock,overlap_to=via or left[1],
                includes_shutter=not via,
                single_groups=len(groups),paired_groups=len(pairs),failed=failed,
                onset_stress_s=slow,
                assumption="Common outage and adverse observed layout differences. No population guarantee.")


def required_pairs(s,costs,opt,proof,via):
    """Find a resource-feasible continuation before comparing optional speed.

    An ordinary first request leaves the other IDs in the offered order.
    Compare to every supported subsequent partition, allowing the same
    number of outstanding repairs and a separate home acknowledgement.
    An untried via needs a serial rollback, so cannot save a reserved slot.
    This is a conditional certificate for the current repair contract.
    """
    from .mobile import distance
    left=route(s)
    losses=proof.get("miss_allowance")
    if (not opt.get("guarded_detail_route") or via or not proof.get("ok") or not left
            or not proof.get("extra_confirmation") or type(losses) is not int or not 0<=losses<=3
            or proof["sends"]>s.sends or len(proof["packets"][0])!=2
            or len(left)+losses+1<=s.sends):
        return None
    pairs=costs.prior.get("released_detail_pairs",())
    minimum=opt["min_rows"]
    if (len(pairs)<minimum or len({x["group"] for x in pairs})!=len(pairs)
            or any(x["ok"] is not True or not isfinite(x["duration"]) or x["duration"]<=0 for x in pairs)):
        return None
    # No claim about service time or a reliability improvement. Reject a
    # previously observed binding failure. An interruption does not become
    # an answer or invalidate the reservation for a functioning service.
    if any(x.get("status") not in ("complete","network_error","timeout")
           for x in costs.prior.get("online_pair_trials",())):
        return None
    span=opt.get("leg_span")
    if not span or not isfinite(span) or span<=0 or any(k not in costs.goals for k in left):
        return None
    def can_reserve(plan):
        return all(len(g)==1 or 0<distance(costs.goals[g[0]],costs.goals[g[1]])<=span for g in plan)
    single=1+min(len(p) for p in layouts(left[1:]) if can_reserve(p))+losses+1
    if single<=s.sends or not can_reserve(proof["packets"]):
        return None
    return dict(remaining=s.sends,first_single_minimum=single,readings=len(proof["packets"]),
                losses=losses,confirmation=1,
                assumption="Ordered partitions, serial repairs, direct pairs subject to live admission.")


def select(s,costs,opt,method,*,committed=None,misses=3,via=None):
    from time import perf_counter
    t=perf_counter()
    left=route(s)
    result=dict(selected="single",why="scope",at=s.at)
    if left and method in ("without-history","flexed"):
        plans=[]
        if committed:
            candidates=[tuple(tuple(k) for k in committed)]
        else:
            candidates=layouts(left)
        for plan in candidates:
            if len(plan[0])!=2:
                continue
            proof=witness(s,plan,opt,misses)
            if proof["ok"]:
                plans.append(proof)
        if plans:
            # Fewest requests, then least return motion, then stable order.
            proof=min(plans,key=lambda q:(q["sends"],q["motion"],q["packets"]))
            result.update(proof=proof,target=left[1])
            needed=required_pairs(s,costs,opt,proof,via) if not committed else None
            if needed:
                # The only complete ordering within this consent and
                # request envelope is the fallback itself. No optional
                # time/risk benefit is assigned to this decision.
                result.update(selected="combine",why="joint-continuation",necessity=needed)
            elif (method=="without-history" and opt.get("fixed_separate") and not committed
                    and witness(s,tuple((k,) for k in left),opt,misses)["ok"]):
                result.update(selected="single",why="fixed-separate",alternative_proof=proof,
                              proof=witness(s,tuple((k,) for k in left),opt,misses))
            elif committed or method=="without-history":
                result.update(selected="combine",why="carry-over" if committed else "fixed-legal")
            else:
                price=timing(s,costs,opt,via=via)
                result.update(value=price,why=price["reason"])
                if price["reason"]=="matched":
                    if price["gain_s"]>opt["margin"] and price["risk_delta"]<=0:
                        result.update(selected="combine",why="paired-bound")
                    else:
                        result.update(why="preserve")
        else:
            result.update(why="no-admitted-layout")
    result["compute_s"]=perf_counter()-t
    if result["compute_s"]>opt["compute_ms"]/1000.:
        result.update(selected="single",why="calculation-limit")
    return result
class DetailContinuation:
    """Attach a released detail option to the next ordinary controller call."""
    def __init__(self):
        self.book=()
        # Guarded schedules reserve later requests. They do not grant a
        # third movement while two photographed IDs are still being read.
        self.suffix=()
        self.suffix_grant=None
        self.debt=()
        self.misses=3
        self.last_front=None
        self.active=None
        self.blocked=False
        self.attached_grant=None

    def track_front(self,group,grant):
        if self.last_front or self.misses!=3:
            raise ValueError("An active repair reservation cannot be issued twice")
        self.last_front=(tuple(group),grant,0,0)

    def front_receipt(self,loop,data,reply,before):
        """One three-omission allowance for the linked packet and its return.

        Count explicitly requested, unfilled fronts in the live loop, not
        visits, successful repairs or the extra request for an instruction.
        Do not transfer any credit until all the fronts have been bound.
        """
        if not self.last_front:
            return
        from .detail_route import same_scope
        from .mobile_execution import shown_ids
        group,grant,used,step=self.last_front
        ledger=loop.ledger
        action=reply.get("action") if isinstance(reply,dict) else None
        if (not same_scope(grant,loop.robot.intent) or grant.order!=ledger.offer or not loop.robot.fresh()
                or ledger.conflict or ledger.violations or loop.step<=step or not isinstance(action,dict)
                or action.get("immediate") or action.get("type") not in ("move","record") or reply.get("report")):
            self.last_front=None
            return
        jobs=data.get("pending_surveys") or [data.get("pending_recheck") or dict(
                   station=data["geometry"]["station"],image_id=data["current_image_id"])]
        asked=[j["station"] for j in jobs]
        if (len(set(asked))!=len(asked) or not set(asked)<=set(group) or set(asked)&set(before)
                or set(asked)!=set(group) and not step
                or any(j.get("image_id") not in shown_ids(data) for j in jobs)):
            self.last_front=None
            return
        used+=sum(k not in ledger.facts for k in asked)
        if used>3:
            self.last_front=None
            self.misses=-1
            return
        self.last_front=(group,grant,used,loop.step)
        if all(type(ledger.facts.get(k)) is bool for k in ledger.sites):
            self.last_front=None
            self.misses=min(self.misses,3-used)
            loop.protected=min(loop.protected,self.misses)
            loop.robot.log("shared-repair-budget",step=loop.step,used=used,remaining=self.misses)

    def clear(self):
        self.book=()
        # Guarded schedules reserve later requests. They do not grant a
        # third movement while two photographed IDs are still being read.
        self.suffix=()
        self.suffix_grant=None
        self.debt=()
        self.active=None
        self.attached_grant=None

    def consider(self,loop):
        from hashlib import sha256
        from time import monotonic
        from .mobile import State
        self.active=None
        r=loop.robot
        ledger=loop.ledger
        at=r.active()
        if (not loop.options.get("pair_details") or loop.method not in
                ("flexed","without-history","without-transit","without-front-merge") or not loop.model
                or loop.releases or loop.recovery_due or loop.retained or self.blocked or self.debt
                or not at.startswith("D") or at in ledger.facts or not ledger.permits(at)
                or not ledger.offer or not r.fresh() or ledger.conflict or ledger.violations
                or r.scene["catalog"]["scene_conditions"].get("dynamic") is not False):
            return
        def state():
            return State(ledger.offer,ledger.facts,at,0.,r.execution_deadline_monotonic-monotonic(),
                      loop.model.request_budget.limit-loop.model.calls,3,r.motion_limit-r.flight.motion,
                      verified_finish=r.intent.on_finish)
        left=route(state())
        if len(left)<2 or (len(left)>2 and not loop.options.get("multi_detail")):
            return
        if self.book and (tuple(k for g in self.book for k in g)!=left or len(self.book[0])!=2):
            self.clear()
        if not loop.held:
            loop.held=r.observe()
        frame,geometry=loop.held
        if frame["epoch"]!=r.epoch or frame["key"]!=at or sha256(frame["data"]).hexdigest()!=frame["sha256"]:
            raise ValueError("Reached detail has no matching exposure")
        s=state()
        if loop.options.get("guarded_detail_route"):
            from .detail_route import attempt
            attempt(self,loop,s,frame,geometry)
            return
        # Archived direct-only configuration. Disabled in live dispatch.
        choice=select(s,r.costs,loop.options,loop.policy_method,committed=self.book,misses=self.misses)
        r.log("detail-choice",step=loop.step+1,first=frame["exposure"],pending=left,**choice)
        if choice["selected"]!="combine":
            return
        target=choice["target"]
        if (choice["proof"].get("miss_allowance",-1)<loop.protected
                or not r.single_leg(target) or not r.fresh() or s.facts!=ledger.facts or ledger.conflict
                or ledger.violations or ledger.offer!=s.order or r.active()!=at
                or loop.model.request_budget.limit-loop.model.calls!=s.sends
                or choice["proof"]["seconds"]>=r.execution_deadline_monotonic-monotonic()
                or choice["proof"]["motion"]>=r.motion_limit-r.flight.motion):
            r.log("detail-cancelled",step=loop.step+1,site=target)
            return
        loop.archive()
        old=loop.releases[-1]["image_id"]
        r.log("collect-detail-before-send",step=loop.step+1,origin=at,site=target,source=old,
              exposure=frame["exposure"])
        r.move(target,single=True)
        loop.held=r.observe()
        self.active=(dict(frame,image_id=old),geometry,loop.held[0])
        self.book=tuple(tuple(g) for g in choice["proof"]["packets"][1:])

    def inputs(self,loop,data,images):
        from hashlib import sha256
        from .mobile_execution import bound_pair_images
        first,geometry,second=self.active
        new=dict(second,image_id=data["current_image_id"])
        before=dict(data,geometry=geometry,current_image_id=first["image_id"],view_history=data["view_history"][:-1])
        anchor=data["view_history"][0]
        amended=bundle(before,first,new,data["geometry"],loop.ledger.offer,
                    [r.name for r in loop.ledger.outstanding],loop.ledger.released,0.,anchor,
                    schema=getattr(loop.ledger,"schema",None))
        attached=bound_pair_images(loop.robot,data,images,amended)
        if any(meta["sha256"]!=sha256(raw["data"]).hexdigest()
               for meta,raw in zip((first,new),attached[1:])):
            raise ValueError("Mismatched close-up images")
        loop.robot.log("detail-input",step=loop.step,fields=amended["pending_details"],
                       exposures=[first["exposure"],second["exposure"]])
        return amended,attached,loop.system+NOTICE

    def after_request(self,loop,reply,prior_offer,at,attached,data,facts):
        """Account for requested, unfilled IDs independently of the new action."""
        from .mobile_execution import shown_ids
        unanswered=()
        if (loop.options.get("guarded_detail_route") and not self.active and not attached
                and all(type(facts.get(k)) is bool for k in loop.ledger.sites)
                and not loop.ledger.violations and not loop.ledger.conflict and loop.robot.fresh()):
            jobs=(data.get("pending_details") or [data.get("pending_recheck") or
                  dict(station=at,image_id=data["current_image_id"])])
            unanswered=tuple(v["station"] for v in jobs if v["station"].startswith("D")
                  and v.get("image_id") in shown_ids(data) and v["station"] not in facts
                  and loop.ledger.permits(v["station"]) and v["station"] not in loop.ledger.facts)
        return self.receipt(loop,reply,prior_offer,at,attached=attached,unanswered=unanswered)

    def receipt(self,loop,reply,prior_offer,at,*,attached=(),unanswered=()):
        """Never infer a missing identifier. Stop speculative travel until repaired."""
        if not isinstance(reply,dict) or not isinstance(reply.get("action"),dict):
            self.clear()
            return reply
        action=reply["action"]
        self.blocked=bool(action.get("immediate") is True)
        during_pair=bool(self.active or attached)
        guarded=loop.options.get("guarded_detail_route")
        if attached:
            grant=loop.robot.intent
            if (not grant.on_order or not grant.on_owed or grant.order!=prior_offer
                    or len(attached)!=2 or len(set(attached))!=2 or attached[1]!=at):
                self.clear()
                return reply
            self.attached_grant=grant
        if (not guarded and self.attached_grant is not None
                and (self.attached_grant!=loop.robot.intent or reply.get("report")
                     or action.get("type") not in ("record","move")
                     or action.get("immediate",False) is not False
                     or action.get("type")=="record" and set(action)!={"type"})):
            # Cancellation never settles or revokes the underlying facts.
            # Stop automatic repair and give the original action back.
            self.clear()
            return reply
        used_before=self.misses
        if self.active or attached:
            expected=attached or (self.active[0]["key"],self.active[2]["key"])
            self.debt=tuple(k for k in reversed(expected) if k not in loop.ledger.facts)
            self.misses-=len(self.debt)
            loop.robot.log("detail-receipt",step=loop.step,accepted=[k for k in expected if k not in self.debt],
                           missing=self.debt,remaining_repairs=self.misses)
            self.active=None
        else:
            if guarded and unanswered:
                # Includes a first single read and a retry. Only actually
                # requested and missing fields consume a repair reservation.
                self.misses-=len(unanswered)
            elif self.debt and at in self.debt and at not in loop.ledger.facts:
                self.misses-=1
            if self.debt and at in self.debt:
                self.debt=tuple(k for k in self.debt if k not in loop.ledger.facts)
        consumed=used_before-self.misses
        if guarded and consumed:
            loop.robot.log("detail-loss",step=loop.step,consumed=consumed,allowance=self.misses)
        if guarded and self.suffix:
            loop.protected=max(0,loop.protected-consumed)
            # A reservation cannot outlive the work it was attached to.
            # In particular an old right must not be revived by re-grant.
            ordered=tuple(k for part in self.suffix for k in part)
            live=tuple(q for q in ordered if q not in loop.ledger.facts)
            from .detail_route import same_scope
            keep=bool(same_scope(self.suffix_grant,loop.robot.intent) and not reply.get("report")
                    and action.get("immediate",False) is False and live==ordered
                    and action.get("type") in ("move","record") and not loop.ledger.conflict
                    and not loop.ledger.violations and self.misses>=0)
            if not self.debt:
                keep=keep and action.get("type")=="move" and loop.robot.resolve(action.get("goal"))==ordered[0]
            loop.robot.log("detail-suffix-receipt",step=loop.step,pending=ordered,consumed=consumed,
                           allowance=self.misses,kept=keep)
            if not keep:
                self.suffix=()
                self.suffix_grant=None
        if not self.debt:
            # A report on two accepted records needs no repair decision.
            self.attached_grant=None
        elif guarded:
            from .detail_route import may_repair
            if not may_repair(self,loop,reply,prior_offer,at):
                self.clear()
                return reply
        if (self.blocked or prior_offer!=loop.ledger.offer or loop.ledger.violations or
                loop.ledger.conflict or not loop.robot.fresh() or self.misses<0):
            self.clear()
            return reply
        if self.debt and action.get("type")=="record" and not reply.get("report"):
            if guarded and (not during_pair or len(self.debt)!=1):
                # The optional repair applies to this pair's own receipt
                # only. Two omissions never authorize a later movement.
                loop.robot.log("detail-repair-held",step=loop.step,pending=self.debt)
                return reply
            due=self.debt[0]
            if at!=due and loop.ledger.permits(due) and loop.model.calls<loop.model.request_budget.limit:
                loop.robot.log("detail-repair",step=loop.step,origin=at,target=due)
                return dict(reply,action=dict(type="move",goal=due))
        if self.debt and action.get("type")=="move":
            goal=loop.robot.resolve(action.get("goal"))
            if goal not in self.debt:
                # A new task or unrelated pose overrides the conditional booking.
                self.clear()
            elif goal!=self.debt[0]:
                # Both items were omitted. The controller still chooses which
                # one to recheck first. Do not discard unrelated later pairs.
                self.debt=(goal,)+tuple(k for k in self.debt if k!=goal)
                loop.robot.log("detail-repair-order",step=loop.step,origin=at,
                               debt=self.debt,booked=self.book,remaining_repairs=self.misses)
        return reply
