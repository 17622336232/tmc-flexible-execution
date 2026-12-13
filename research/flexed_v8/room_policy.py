"""Small closed-view specialization of the same V8 work and price checks.

A proposal must come from an earlier ordinary answer. All obligations must
be accounted for before modifying the next real dispatch. Unknown jobs,
partial interpretations and uncertain handoffs keep the original action.
"""
from dataclasses import dataclass, asdict
from itertools import product
from math import inf,isfinite
from statistics import median
from time import perf_counter
from .evidence import HEADINGS
from .experience import Price,Sample,choose,survival,windows,continuation_history,entry_stress
from .proof import Load,Segment,Limits,certify
from .schedule import Clock
from .history import percentile
from .branches import discover_branch,Durations,decide as branch_decision
from .final_pair import select_pair


@dataclass(frozen=True)
class Tail:
    current: str
    target: str
    finish: str
    trigger: str = ""
    wanted: bool = True
    return_only: bool = False
    may_collect: bool = False
    may_pair: bool = False
    pending: tuple = ()
    subsequent: tuple = ()


@dataclass(frozen=True)
class Cost:
    outbound: float
    inbound: float
    finish_current: float
    finish_target: float
    shutter: float
    read: float
    follow: float
    pair: float
    verify: float


def identify(ledger,view):
    """Keep the generic GPT path unless the model itself covered the residual scope."""
    if not ledger or not view or not ledger.active():
        return None
    pending=ledger.active()
    if set(pending)!=set(ledger.contract.remaining(ledger.facts)):
        return None
    here=[r for r in pending if r.view==view and r.permits("read",ledger.facts)]
    there=[r for r in pending if r.view!=view]
    if not here or len(here)+len(there)!=len(pending) or len({r.view for r in there})>1:
        return None
    if any(r.gate!=r.report_gate or r.fresh_after for r in pending):
        return None
    names=tuple(r.name for r in here)
    finish=ledger.contract.finish
    if not there:
        if view==finish:
            return None
        return Tail(view,finish,finish,return_only=True,pending=names)
    target=there[0].view
    unresolved={r.gate for r in there if r.gate and r.gate[0] not in ledger.facts}
    if len(unresolved)>1 or any(g[0] not in names for g in unresolved):
        return None
    gate=next(iter(unresolved),())
    if gate and any(r.gate!=gate for r in there):
        # A separate judgment that shares the same source must not be dropped.
        # Its untriggered sibling cannot be merged into a current prompt.
        return None
    # Other live sources require their own continuity checks and stay native.
    if any(p.view==target for p in ledger.photos.values()):
        return None
    allow=all(r.allow_early and r.permits("photo",ledger.facts) and r.permits("move",ledger.facts) for r in there)
    paired=(not gate and allow and all(r.permits("read",ledger.facts) for r in there)
            and finish==target and len(here)==len(there)==1)
    return Tail(view,target,finish,*(gate or ("",True)),may_collect=allow,may_pair=paired,
                pending=names,subsequent=tuple(r.name for r in there))


def continuation(tail,mode,q,outcome="need"):
    """Single valid suffix. The first unknown requires a bounded recapture.

    Returns elapsed time through the measured terminal handoff, including
    any required return. Only final-check replies may release a report.
    """
    c=Clock()
    if mode=="defer":
        # Both items are independently released before committing to this move.
        if not tail.may_pair:
            raise ValueError("Unreleased pair")
        c.do("move","next",q.outbound)
        c.do("photo","next",q.shutter)
        c.do("model","paired",q.pair,c.body)
        if outcome.startswith("retry"):
            # One correction turn can re-acquire at the previous pose.
            c.do("move","previous",q.inbound,c.slot+q.verify)
            c.do("photo","repair",q.shutter)
            c.do("model","repair",q.read,c.body)
            c.do("move","finish",q.finish_current,c.slot+q.verify)
        return c
    c.do("model","current",q.read)
    at_target=False
    held=False
    if mode=="advance":
        if not tail.may_collect and not tail.return_only:
            raise ValueError("No capture permission")
        c.do("move","next",q.outbound)
        at_target=True
        if not tail.return_only:
            c.do("photo","next",q.shutter)
            held=True
    if outcome.startswith("retry"):
        if at_target:
            c.do("move","previous",q.inbound,c.slot+q.verify)
            at_target=False
        c.do("photo","repair",q.shutter,c.slot+q.verify)
        c.do("model","repair",q.read,c.body)
    if outcome.endswith("need") and not tail.return_only:
        if not at_target:
            c.do("move","next",q.outbound,c.slot+q.verify)
            at_target=True
        if not held:
            c.do("photo","next",q.shutter)
        c.do("model","next",q.follow,max(c.slot+q.verify,c.body))
    home=q.finish_target if at_target else q.finish_current
    if home:
        c.do("move","finish",home,c.slot+q.verify)
    return c


def certificate(tail,mode,state,opts,until=inf):
    """Hard feasibility is separate from empirical timing. Use full stated windows.

    Static simulator with mains power, in-place measured turns, no hidden extra
    camera, one service slot. Failure outside one recovery or a skill bound
    keeps an explicit incomplete handoff. No success inferred from this proof.
    """
    if not (tail.target in HEADINGS and tail.finish in HEADINGS and tail.current in HEADINGS):
        return None
    def move(a,b):
        return abs(HEADINGS[a]-HEADINGS[b])*opts["turn_limit"]
    service=opts["service_limit"]
    hard=Cost(move(tail.current,tail.target),move(tail.target,tail.current),
              move(tail.current,tail.finish),move(tail.target,tail.finish),opts["shutter_limit"],
              service,service,service,opts["check_limit"])
    # Local program contains the in-flight service itself. Scenario labels
    # select a suffix only after receipt. Guard authority is checked upstream.
    outcomes=("need","skip","retry-need","retry-skip") if tail.trigger else ("need","retry-need")
    local={}
    for y in outcomes:
        c=continuation(tail,mode,hard,y)
        calls=sum(k=="model" for a,b,k,n in c.spans)
        local[(y,)]=Load(c.end+opts["check_limit"],sends=calls,exit=tail.finish)
    seg=Segment("pending-to-delivery",("receipt",),local,entry=tail.current,exit=tail.finish)
    # Grant a bounded planning/dispatch margin even before committing.
    return certify((seg,),{"receipt":outcomes},{"receipt":0.},
                   Limits(state["remaining"],sends=state["sends"],origin=tail.current,destination=tail.finish),
                   prefix=Load(opts["check_limit"],exit=tail.current),until=until)


def observed_background(history,ledger,opts):
    """An already observed initial photo can select an earlier cost stratum.
    Only motion and shutter durations are keyed by visible RGB, never labels,
    task identifiers, fields or saved responses. Unseen scenes use pooled times.
    """
    if not opts.get("context_costs") or not ledger or not ledger.photos:
        return history
    initial=min(ledger.photos.values(),key=lambda x:x.clock)
    local=history.get("view_costs",{}).get(initial.digest)
    minimum=opts["min_motion"]
    pooled={k:median(v) for k,v in history.get("repeat_samples",{}).items() if len(v)>=minimum}
    if not local:
        return {**history,"repeats":pooled} if pooled else history
    moves={k:v for k,v in local["moves"].items() if len(v)>=minimum}
    repeats={k:median(v) for k,v in local["revisits"].items() if len(v)>=minimum}
    return {**history,"motions":{**history["motions"],**moves},"repeats":{**pooled,**repeats},
            "tours":local.get("tours",[]),
            "captures":local["captures"] if len(local["captures"])>=minimum else history["captures"]}


def physical_prices(history,recent):
    costs={}
    default=history["archival_motion"]["successes"]["median"]
    for a,b in product(HEADINGS,repeat=2):
        key=a+b
        if a==b:
            costs[key]=0.
            continue
        measured=history["motions"].get(key,[])
        default_price=median(measured) if measured else abs(HEADINGS[a]-HEADINGS[b])*default
        if key in recent:
            default_price=(default_price+2*median(recent[key][-3:]))/3.
        costs[key]=default_price
    shutter=median(history["captures"])
    if recent.get("photo"):
        shutter=(shutter+2*median(recent["photo"][-3:]))/3.
    return costs,shutter


def groups_for(tail,history,recent,state,opts):
    """Medium is the price anchor. Max is used only as labelled scenario stress.

    Some nominal services and future movement are common to both arms. We
    retain their clocks under each sample, including tight-deadline effects.
    """
    medium=history["medium"]
    pairs=history["pair"]
    motion,shutter=physical_prices(history,recent)
    parent=[Sample(x["key"],x["block"],x["duration"],(),
                   "complete" if x["ok"] else "censored") for x in medium]
    survivors,ambiguous=survival(parent,state.get("elapsed",0.))
    if (ambiguous or len(survivors)<opts["min_medium"] or any(x.status!="complete" for x in survivors)
            or history["archival_motion"]["fail"]):
        return {},{},False
    gate=[r for r in history["latest_events"] if tail.trigger in r["answers"]
          and r.get("views",{}).get(tail.trigger)==tail.current]
    matched=[r for r in medium if r["n"]==state["images"]]
    groupings={}
    sample_cost={}
    m=motion
    durations=[x["duration"] for x in medium if x["ok"]]
    residuals=[x.duration-state.get('elapsed',0.) for x in survivors]
    past=[x["seconds"] for x in pairs if x["ok"] and x["seconds"]]
    quality=len(past)>=opts["min_pair"] and len(past)==len(pairs)
    # Close scarce classes conservatively. There must be observed aggregate
    # support for the additional request form and two independent camera views.
    if tail.trigger and (len(gate)<opts["min_trigger"] or len({x["block"] for x in gate})<2):
        return {},{},quality
    def add(key,block,read,follow,pair,outcome,scale=1.,weight=1.):
        q=Cost(m[tail.current+tail.target]*scale,m[tail.target+tail.current]*scale,
               m[tail.current+tail.finish]*scale,m[tail.target+tail.finish]*scale,
               shutter*scale,read,follow,pair,opts["parse_price"])
        sample_cost[key]=q
        return Sample(key,block,read,(outcome,),weight=weight)
    avg_pair=median(past) if past else state["remaining"]
    avg=median(durations)
    pool=[]
    if tail.trigger:
        # Preserve each old return and latency together within its tier.
        # Transfer via a profile-specific scale, never as a medium observation.
        raw=median([x["seconds"] for x in gate])
        threshold=state.get("elapsed",0.)
        for row in gate:
            latency=row["seconds"]*avg/raw
            if latency<=threshold:
                continue
            outcome="need" if row["answers"][tail.trigger] is tail.wanted else "skip"
            pool.append(add(row["key"],str(row["block"]),latency-threshold,avg,avg_pair,outcome))
        groupings=windows(pool,n=opts["resamples"],minimum=opts["min_trigger"])
        if not groupings:
            return {},{},quality
        # Explicit workload shift/low-frequency unknowns. Keep support at
        # the other extreme instead of assuming the historical gate is stable.
        groupings["opposite-load"]=[add("false-shift","stress",min(residuals),avg,avg_pair,"skip",1.25,.75),
                                    add("true-shift","stress",min(residuals),avg,avg_pair,"need",1.25,.25)]
    else:
        for n,row in enumerate(survivors):
            latency=row.duration-state.get("elapsed",0.)
            if matched and not state.get("elapsed"):
                latency=(latency+median(x["duration"] for x in matched))/2
            pair=past[n%len(past)] if past else state["remaining"]
            pool.append(add(row.key,row.block,latency,avg,pair,"need"))
        groupings=windows(pool,n=opts["resamples"],minimum=opts["min_medium"])
        if not groupings:
            return {},{},quality
        groupings["quick-original"]=[add("fast","stress",min(residuals),min(durations),
            max(past)*opts["pair_inflation"] if past else state["remaining"],"need",1.2)]
    # Historical terminal failures/timeouts are kept as a whole-run failure,
    # never used as an invented residual service time. Common endpoint outage
    # has no time saving. Incomplete ordinary replies additionally cost recovery.
    old=history["legacy_status"]
    network=1.-old.get("complete",0)/max(1,sum(old.values()))
    groupings["failure-stress"]=[add("normal","stress",median(residuals),avg,avg_pair,"need",weight=(1-network)*.9),
                                 add("repair","stress",median(residuals),avg,avg_pair,"retry-need",weight=(1-network)*.1),
                                 add("down","stress",median(residuals),avg,avg_pair,"outage",weight=max(network,.001))]
    return groupings,sample_cost,quality


def next_check(option,history,settings):
    """One prespecified review while still waiting. Never postpone a sent request."""
    if (not settings.get("pending_review") or option["selected"]!="wait"
            or option["why"]!="preserve" or not any(
                name in option.get("scores",{}) and option.get("proof",{}).get(name,{}).get("admitted")
                for name in ("advance","P","G"))):
        return None
    observed=[x["duration"] for x in history["medium"] if x["ok"]]
    if not observed:
        return None
    delay=percentile(observed,.25)
    if delay<=0 or sum(t>delay for t in observed)<settings["min_medium"]:
        return None
    return delay


def select(ledger,view,history,recent,state,opts,method="flexed"):
    started=perf_counter()
    until=started+opts["compute_ms"]/1000
    # Never let a caller substitute a phase flag for an actual receipt.
    entry=ledger.receipts[0] if ledger and ledger.receipts else {}
    confirmed=bool(entry.get("accepted") and entry.get("epoch")==ledger.epoch
                   and set(entry["accepted"])&ledger.facts.keys() and not ledger.unbound and not ledger.conflict)
    state={**state,"accepted_entry":confirmed}
    history=continuation_history(observed_background(history,ledger,opts),state,opts)
    physical_only=history.get("entry_stress",{}).get("physical_only",False)
    # A selection ablation may omit prices, never service-availability guards.
    if (method=="without-history" and any(not r["ok"] for r in history.get("medium",[]))):
        return dict(selected="wait",why="unresolved-service",proof={},scores={},tail=None,
                    compute_ms=(perf_counter()-started)*1000)
    if opts.get("branch_orders") and method!="common":
        branch=discover_branch(ledger,view)
        if branch:
            motion,shutter=physical_prices(history,recent)
            next_times=[x["duration"] for x in history["medium"] if x["ok"] and x["n"]>=state["images"]]
            price=Durations(motion,shutter,median(next_times) if next_times else opts["service_limit"],
                            opts["parse_price"],history.get("repeats",{}))
            return branch_decision(branch,history,state,opts,method,price,started,until)
    tail=identify(ledger,view)
    if (tail and tail.return_only and opts.get("revisit_support",history.get("phase_clock") is True) and
            any(p.view==tail.target for p in ledger.photos.values())):
        leg=tail.current+tail.target
        if leg in history.get("repeats",{}):
            history={**history,"motions":{**history["motions"],leg:[history["repeats"][leg]]}}
    reason="missing-bound-work"
    result=dict(selected="wait",why=reason,scores={})
    details={}
    if tail and method=="common":
        result["why"]="schedule-disabled"
    if tail and method!="common":
        candidates=["wait"]
        neutral=(not tail.trigger and not tail.return_only and tail.target==tail.finish)
        if (method!="without-early" and (tail.may_collect or tail.return_only)
                and (not physical_only or neutral)):
            candidates.append("advance")
        if not physical_only and method!="without-defer" and tail.may_pair and not state.get("elapsed"):
            candidates.append("defer")
        for m in candidates:
            proof=certificate(tail,m,state,opts,until)
            if proof:
                details[m]=dict(admitted=proof.admitted,reason=proof.reason,
                                bound=proof.bound if isfinite(proof.bound) else None,leaves=proof.leaves)
        admitted=[m for m in candidates if details.get(m,{}).get("admitted")]
        if "wait" not in admitted:
            result["why"]="unverified-handoff"
        elif len(admitted)==1:
            result["why"]="no-legal-alternative"
        else:
            groups,prices,paired=groups_for(tail,history,recent,state,opts)
            def evaluate(mode,sample):
                if sample.outcome[0]=="outage":
                    return Price(state["remaining"],state["remaining"],1.,1.)
                plan=continuation(tail,mode,prices[sample.key],sample.outcome[0])
                t=plan.end+opts["parse_price"]
                failed=float(t>state["remaining"])
                estimate=Price(min(t,state["remaining"]),min(t,state["remaining"]),failed,failed)
                return entry_stress(estimate,history,state["remaining"])
            if method=="without-history":
                result.update(selected="advance" if "advance" in admitted else "wait",why="earliest-eligible")
            else:
                result=choose("wait",admitted,groups,evaluate,margin=opts["margin"],
                              max_risk=opts["risk"],quality={"advance":True,"defer":paired},
                              overhead=opts["compute_ms"]/1000)
            result["samples"]={k:len(v) for k,v in groups.items() if not k.startswith("blocks-")}
            result["prices"]=asdict(next(iter(prices.values()))) if prices else {}
    if perf_counter()>until:
        result.update(selected="wait",why="budget-expired")
    return dict(**result,proof=details,tail=asdict(tail) if tail else None,
                entry_stress=history.get("entry_stress"),
                compute_ms=(perf_counter()-started)*1000)


def deferred_at_receipt(ledger,view,reply,accepted,history,recent,state,opts,method,now):
    """Only a real record-first reply may replace the next unsent read.
    Reuse an already taken, pinned first frame. The normal GPT agent always
    attaches that frame on the very next turn. No candidate on an existing
    move, report, outstanding service, or unsupported material source.
    """
    started=perf_counter()
    if (not opts.get("mixed_at_receipt") or method in ("common","without-defer")
            or (reply.get("action") or {}).get("type")!="record" or reply.get("report")
            or state.get("elapsed") or len(ledger.photos)!=1 or len(ledger.receipts)!=1):
        return None
    branch=discover_branch(ledger,view)
    tail=identify(ledger,view) if opts.get("final_pair") and not branch else None
    if branch and branch.allow_required:
        trigger,required=branch.trigger,branch.required_fields
    elif tail and tail.may_pair:
        trigger,required=tail.pending[0],tail.subsequent
    else:
        return None
    gate=ledger.contract.fields[trigger]
    source=next(iter(ledger.photos.values()))
    if (not gate.gate or gate.gate[0] not in accepted
            or not gate.permits("read",ledger.facts)
            or not source.usable(gate.name,view,ledger.epoch,now,gate.fresh_after)
            or source.expires<now+state["remaining"]
            or not all(ledger.contract.fields[name].permits("read",ledger.facts)
                       for name in required)):
        return None
    # No new co-read form while the timing profile contains a discarded
    # metadata event. Current confirmed entries can restore overlap only.
    forecast={**state,"images":2,"accepted_entry":False}
    history=continuation_history(observed_background(history,ledger,opts),forecast,opts)
    motion,shutter=physical_prices(history,recent)
    times=[x["duration"] for x in history["medium"] if x["ok"] and x["n"]>=2]
    prices=Durations(motion,shutter,median(times) if times else opts["service_limit"],
                     opts["parse_price"],history.get("repeats",{}))
    if tail:
        decision=select_pair(tail,history,forecast,opts,prices,started,method=method)
    else:
        decision=branch_decision(branch,history,forecast,opts,method,prices,started,
                                 started+opts["compute_ms"]/1000,mixed=True)
    return dict(**decision,source=source.name,source_hash=source.digest,gate=trigger,
                allowed_pair=[trigger,*required])
