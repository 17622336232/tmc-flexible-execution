"""Two successive, authorized primary readings in the original action loop.

A cut is a control decision, not a supplied exception to a permission.
Only a matched calibration of the exact sensor, release context and width
can change the default. No online version ships with fabricated clocks.
"""
from dataclasses import replace
from math import isfinite
from time import perf_counter

from .conditional_choice import Calendar,Prefix,reserve
from .experience import Price,Sample,choose,windows
from .panel_timing import policies,service_span,valid_shape
from .release_context import gate


def applicable(work):
    r,plan=work.robot,work.plan
    opt=work.loop.options
    scope=r.timing_scope
    return bool(work.valid() and r.costs.shots and plan.width_implicit and plan.finish and not plan.batch
        and not plan.combine_follow and not plan.named and not plan.immediate_follow and not plan.priority
        and len(plan.order)==4 and all(k.startswith("S") for k in plan.order)
        and len(plan.follow)==4 and all(k.startswith("D") for k in plan.follow)
        and plan.advance and plan.delay and scope and scope.combine and scope.parallel and scope.defer
        and opt.get("split_survey") and opt.get("guarded_departure") and opt.get("require_write")
        and opt.get("typed_camera") and not any(opt.get(k) for k in
            ("disable_grouping","disable_defer","disable_experience","disable_forward")))


def signature(schema,order,scalar=False):
    from hashlib import sha256
    from .mobile_baselines import read_instruction
    from .scalar_read import shape
    field=schema.name(order[0])
    profile=(shape(schema,field) if scalar else sha256(read_instruction(schema).encode()).hexdigest())
    return (field,gate(schema),tuple(order),profile)


def cases(history,schema,order,cut,limit,*,scalar=False):
    """Keep unsuccessful or uncertain calibration cells as vetoes.

    Agreement is necessary but does not prove that a measurement was
    correct. No evaluator's true labels are exposed to the robot.
    """
    if cut not in (1,2,3):
        raise ValueError("Bad split")
    field,release,sites,digest=signature(schema,order,scalar)
    rows=[]
    seen=set()
    for row in history:
        if (row["field"],row["release"],tuple(row["order"]),row["instrument"],row["cut"])!=(
                field,release,sites,digest,cut):
            continue
        name=row["block"]
        if not name or name in seen or not row["bound"] or row["agree"] is not True:
            return (), "unmatched-or-conflicting"
        seen.add(name)
        if any(not valid_shape(row[key],width,limit) for key,width in (("each",4),("joint",1),("split",2))):
            return (), "missing-or-uncertain"
        if scalar and (cut!=3 or row.get("shared_last") is not True or any(
                row["each"][k][-1]!=row["split"][k][-1] for k in ("duration","write_s"))):
            return (), "non-paired-service"
        if (row["each"]["values"]!=row["split"]["values"] or
                row["joint"]["values"]!=row["split"]["values"]):
            return (), "different-receipt"
        values=row["split"]["values"]
        if any((not schema.valid(field,v)) if field!="reading" else type(v) is not bool for v in values):
            return (), "unknown-outcome"
        rows.append(row)
    return tuple(rows), ""


def residual(rows,leg,age,options):
    fee=options["compute_ms"]*.001
    if not isfinite(leg) or leg<=0 or not isfinite(age) or age<0:
        return None
    live=[s["split"]["duration"][0]-s["split"]["write_s"][0]-age for s in rows]
    gains=[min(leg,x) for x in live if x>0.]
    if len(gains)<options["min_rows"] or min(gains)<=options["margin"]+fee:
        return None
    return dict(gain_s=min(gains)-fee,blocks=len(gains))


def price(rows,legs,cut,extra,loss,options,*,can_advance=True,terminal_credit=False):
    """Price two fixed policies and the proposed split at the same handoff.

    Compare with both immediate checks and a fully overlapped stream, as
    well as the single full-row request. The split gets at most ONE leg
    during its initial read and no exposure credit during this leg.
    When still permitted, stress the last window by giving the full
    incumbent the longer residual its own last read can hide on a
    common suffix. A dedicated matched rollout checks different tails.
    No positive credit on a shared terminal failure.
    """
    samples=[]
    leg=legs["motion"][cut-1]
    fee=options["compute_ms"]*.001
    if (not can_advance or not residual(rows,leg,0.,options)
            or not residual(rows,leg,fee,options)):
        leg=0.
    for i,r in enumerate(rows):
        each,all_at_once,candidate=(r[k] for k in ("each","joint","split"))
        single=min(service_span(each,legs["full"]),sum(each["duration"])+extra)
        ref=min(single,all_at_once["duration"][0])
        # A shorter journey reduces how much of the first read can
        # be hidden. Charge the next boundary check, too.
        first,second=candidate["duration"]
        write=candidate["write_s"][0]
        exposed=max(write,first-leg)+second
        if terminal_credit:
            # Same physical continuation at the last station. Cumulative
            # blocking difference between two jobs with common work d
            # is extremal at d=0 or at full overlap. Check both endpoints.
            def tail(job):
                return job["duration"][-1]-job["write_s"][-1]
            single-=max(0.,tail(each)-tail(candidate))
            joint=all_at_once["duration"][0]-max(0.,tail(all_at_once)-tail(candidate))
            ref=min(single,joint)
        gain=ref-exposed
        samples.append(Sample(str(i),r["block"],max(first,second,ref),(min(gain,gain*(1.-loss)),)))
    sets=windows(samples,n=options["resamples"],minimum=options["min_rows"])
    if leg>0. and sets:
        # Price a conservative fallback in which the biggest planned
        # overlap of one otherwise normal layout cannot be dispatched.
        worst=max(range(len(rows)),key=lambda j:min(leg,rows[j]["split"]["duration"][0]-
                                                          rows[j]["split"]["write_s"][0]))
        job=rows[worst]["split"]
        debit=min(leg,job["duration"][0]-job["write_s"][0])
        x=samples[worst]
        denied=replace(x,key="closed-"+x.key,outcome=(x.outcome[0]-debit,))
        sets["one-withdrawal"]=[denied if v is x else v for v in samples]
    def delta(mode,x):
        bound=abs(x.outcome[0])
        v=bound if mode=="keep" else bound-x.outcome[0]
        return Price(v,v)
    return choose("keep",("split",),sets,delta,margin=options["margin"],
                  overhead=2.*options["compute_ms"]*.001)


def compare(work,frame,incumbent,started):
    opt=work.loop.options
    plan=work.plan
    r=work.robot
    source=r.costs.prior.get("split_history",())
    limit=started+opt["compute_ms"]*.001
    answer=dict(incumbent)
    log={}
    def finish(reason):
        answer.update(segment_check=reason,segments=log,compute_s=perf_counter()-started)
        if perf_counter()>=limit:
            return dict(preferred=incumbent["preferred"],selected=incumbent["preferred"],changed=False,
                        why="calculation-limit",segment_check="calculation-limit",compute_s=answer["compute_s"])
        return answer
    if (frame.pending or not applicable(work) or not source or plan.split_at or work.saved or work.historical
            or work.book.facts or any(not work.book.permits(s) for s in plan.order)
            or frame.at!=plan.order[0] or incumbent.get("why")=="calculation-limit"):
        return finish("unsupported")
    if (any(x.get("synthetic") for x in source) and
            (r.epoch!="controlled" or not hasattr(r.flight,"spans") or not hasattr(r.flight,"now"))):
        return finish("no-simulated-input")
    schema=work.book.schema
    from .scalar_read import enabled
    scalar=enabled(r,schema.name(plan.order[0]))
    pending={}
    for cut in (1,2,3):
        rows,mismatch=cases(source,schema,plan.order,cut,opt["service_bound"],scalar=scalar)
        if not mismatch and len(rows)>=opt["min_rows"]:
            pending[cut]=rows
        log[cut]=dict(blocks=len(rows),reason=mismatch or ("supported" if cut in pending else "too-few-blocks"))
    if not pending:
        return finish("insufficient-support")
    sweep=replace(plan,follow=incumbent.get("return_order",plan.follow))
    joint=replace(sweep,batch=True)
    worlds=list(plan.active_bits({}))
    balance=replace(frame,seconds=frame.seconds-opt["compute_ms"]*.001)
    memo={}
    def proof(p,later):
        routes={p.route({},state,later) for state in worlds}
        return reserve(routes,balance,r.flight.goals,opt,legs=memo,until=limit)
    if not all(proof(p,d)["ok"] for p,d in ((plan,work.delayed),(sweep,True),(joint,False))):
        return finish("unverified-incumbent")
    cal=Calendar(plan,schema,frame,r.costs,opt,0.)
    adjustments=[policies(plan,sweep,joint,cal,w,delayed=work.delayed) for w in worlds]
    extra=min(x for x,y in adjustments)
    loss=max(y for x,y in adjustments)
    motion=[cal.move(a,b) for a,b in zip(sweep.order,sweep.order[1:])]
    legs=dict(full=[x+cal.shot for x in motion],motion=motion)
    eligible=[]
    for cut,rows in pending.items():
        if perf_counter()>=limit:
            return finish("calculation-limit")
        altered=replace(sweep,split_at=cut)
        if any(altered.route({},w,True)[2:]!=joint.route({},w,False)[1:] for w in worlds):
            return finish("changed-follow")
        cert=proof(altered,True)
        if not cert["ok"]:
            log[cut].update(reason="no-continuation")
            continue
        # Check the existence of a first-leg schedule as well as the
        # ability to wait. The actual launch will recheck all resources.
        worst=(cut-1)*opt["move_bound"]
        at_read=replace(balance,at=plan.order[cut-1],pending=True,
                        motion=balance.motion-worst,seconds=balance.seconds-worst-
                        cut*(opt["check_bound"]*2+opt["photo_bound"]))
        steps={altered.route({},w,True) for w in worlds}
        arm=Prefix("G",(plan.order[cut],),True)
        g=reserve(steps,at_read,r.flight.goals,opt,arm,until=limit)
        log[cut].update(move_reserved=g["ok"])
        test=price(rows,legs,cut,extra,loss,opt,can_advance=g["ok"],
                   terminal_credit=not plan.collective)
        score=test["scores"]["split"]
        log[cut].update(score)
        if score["accepted"]:
            eligible.append((score["gain_s"],-cut,cert))
    if not eligible:
        return finish("preserve")
    gain,negative,proof=max(eligible)
    answer.update(selected="split",changed=True,set_deferred=True,why="two-stage-survey",
                  split_at=-negative,proof=proof,prior_choice=incumbent["selected"],split_gain_s=gain)
    return finish("paired-bound")


def first_move(work,frame,known,age,allowed,until):
    """After write: recheck the prefix against the *current* request.

    Both policies need the next primary in all outcomes. Commit one
    motion only, never bill a forecasted shutter or another response.
    """
    r,plan=work.robot,work.plan
    opt=work.loop.options
    out=dict(selected="W",delayed=work.delayed,age_from="local-write",elapsed=age,
             why="unsupported-split-move",alternatives=["G"],scores={})
    if (not applicable(work) or not frame.pending or not plan.split_at or not work.delayed
            or known or work.group!=plan.order[:plan.split_at] or work.group[-1]!=frame.at
            or not isfinite(age) or age<0. or perf_counter()>=until):
        return out
    target=plan.order[plan.split_at]
    if target not in allowed or not work.book.permits(target):
        return out
    routes={plan.route({},w,True) for w in plan.active_bits({})}
    if any(len(route)<2 or route[1][0]!=target for route in routes):
        return out
    check=reserve(routes,frame,r.flight.goals,opt,Prefix("G",(target,),True),until=until)
    if not check["ok"]:
        return dict(out,why="unverified-split-next",proof=check)
    job=work.book.schema
    from .scalar_read import enabled
    rows,err=cases(r.costs.prior.get("split_history",()),job,plan.order,plan.split_at,opt["service_bound"],
                  scalar=enabled(r,job.name(plan.order[0])))
    if err:
        return out
    leg=Calendar(plan,job,frame,r.costs,opt,age).move(frame.at,target)
    score=residual(rows,leg,age,opt)
    if not score or perf_counter()>=until:
        return dict(out,why="low-support-or-short-residual")
    return dict(out,selected="G",target=target,visits=(target,),proof=check,
                why="common-split-next",scores={"G":score})
