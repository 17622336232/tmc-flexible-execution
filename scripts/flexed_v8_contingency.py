"""Exhaustive conditional order controls. No live model or world truth.

A branch is only a feedback generator. Selection sees the Plan, previous
returned fields, time left, calibrated costs and timing of a pending read.
Keep the logged failed task separate from every hypothetical completion.
"""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass,replace
from itertools import product
from pathlib import Path
from statistics import mean,median
from types import SimpleNamespace

from research.flexed_v8.mobile import Costs,resolve_station,distance
from research.flexed_v8.paired_choice import Window,certificate,decide,first_batch
from research.flexed_v8.dual_sensor import opposite
from research.flexed_v8.task_constraints import compile_plan
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_generalization import config
from scripts.flexed_v8_timing_protocol import BASE,SOURCE,SERIES,controls,frozen

ROOT=BASE/"timing-01"
PLANS=(36,37)
POLICIES=("as_written","known_next","later","flexed","joint_fronts")
FRONTS=("S1","S2","S3","S4")
RATES=(.5,1.,2.)


def restore(cfg,record):
    # No answers to subsequent requests and no evaluator fields.
    settings=controls(cfg)
    schema=settings["inspection"]
    request=record["input"]
    info=request["scene_conditions"]
    goals=info["service_poses"]
    if request["records"] or request["geometry"]["station"]!="H":
        raise ValueError("Not at the opening decision")
    unit=SimpleNamespace(timing_scope=settings["timing_scope"],inspection=schema,
          ledger=SimpleNamespace(schema=schema,sites=FRONTS,collective=schema.collective,
                                 rows={},conflict=[],violations=[]),
          scene={"catalog":{"scene_conditions":info}},epoch=info["state_version"],
          active=lambda:"H",resolve=lambda v:resolve_station(v,goals),fresh=lambda:True)
    plan=compile_plan(unit,record.get("output"),request["authorized_task"])
    if not plan:
        raise ValueError("Unrecognized offer")
    return plan,settings,goals


def fixture(n):
    cfg=config(n)
    path=BASE/cfg["id"]/"flexed"
    reg=read(path.parent/"registration.json")
    if reg["config"]!=cfg:
        raise ValueError("Different setting")
    frozen(cfg,reg)
    from research.flexed_v8.history import digest
    source=path/"private/robot/model_calls.jsonl"
    if digest(source)!=read(path/"digests.json")["private/robot/model_calls.jsonl"]:
        raise ValueError("Unsealed transcript")
    import json
    with source.open() as f:
        first=json.loads(next(f))
    plan,settings,goals=restore(cfg,first)
    if (not plan.gated or plan.named or plan.combine_follow or not plan.advance or not plan.delay
            or plan.order!=FRONTS or set(plan.follow)!={opposite(k) for k in FRONTS}):
        raise ValueError("Not a supported factorial contrast")
    history=read(SOURCE)
    opt=cfg["policy"]
    prices=Costs(goals,dict(read(cfg["history"]),leg_span=opt["leg_span"],two_views=history,series=read(SERIES)))
    service=defaultdict(list)
    for r in history:
        if r["status"]=="complete":
            service[r["field"],r["n"]].append(r["duration"])
    clock={k:median(v) for k,v in service.items()}
    return Context(plan,settings["inspection"],prices,opt,settings["timing_scope"],clock,
                   cfg["deadline"],cfg["motion_budget"],cfg["per_arm"],
                   first["return_monotonic_seconds"]-first["dispatched_monotonic_seconds"])


@dataclass
class Context:
    plan: object
    schema: object
    prices: object
    policy: dict
    scope: object
    clock: dict
    deadline: float
    motion: float
    requests: int
    opening: float
    closed_direct: tuple=()


def masks(collective):
    for bits in product((False,True),repeat=4):
        if not collective or any(bits):
            yield bits


def released(plan,facts,k):
    return k in plan.order or (k in plan.follow and facts.get(opposite(k)) is True
             and (not plan.collective or set(plan.order)<=set(facts)))


def fixed_next(plan,facts,later):
    """A single same-job next leg must be a common prefix of all outcomes."""
    choices=set()
    for bits in plan.active_bits(facts):
        route=plan.route(facts,bits,later)
        choices.add(route[1][0] if len(route)>1 else None)
    site=next(iter(choices)) if len(choices)==1 else None
    return site if site and released(plan,facts,site) else None


def proposal(ctx,mode,plan,facts,later,frame,age=0.):
    if not plan.advance or not ctx.scope.parallel:
        return None,later,"prohibited"
    if mode=="as_written":
        return None,later,"serial"
    if mode=="flexed":
        row=decide(plan,facts,later,frame,ctx.schema,ctx.prices,ctx.policy,age)
        if row["why"]=="calculation-limit":
            raise RuntimeError("Under load, do not publish timing-sensitive control output")
        if row["selected"]=="wait":
            return None,later,row["why"]
        if not row["proof"]["ok"]:
            raise ValueError("Unsigned history decision")
        site,delayed,why=row["target"],row["delayed"],"history"
    elif mode in ("known_next","joint_fronts","later","next_front"):
        delayed=later
        site=fixed_next(plan,facts,delayed)
        why="certain"
        if mode=="next_front" and not site and frame.at in plan.order:
            # Same public single-front task. The next front is mandatory,
            # even if a positive may make this the wrong instant to go.
            remaining=[k for k in plan.order if k not in facts and k!=frame.at]
            if remaining and plan.gated and not plan.batch and not plan.named:
                site=remaining[0]
                why="required-front"
        if not site:
            return None,later,"unresolved"
    else:
        raise ValueError("Unknown control")
    if not released(plan,facts,site):
        raise ValueError("Pending read admitted its own close-up")
    goals=ctx.prices.goals
    if ((frame.at,site) in ctx.closed_direct
            or distance(goals[frame.at],goals[site])>ctx.policy["leg_span"]):
        return None,later,"no-direct-leg"
    proof=certificate(plan,facts,delayed,frame,goals,ctx.policy,advance=site)
    if not proof["ok"]:
        return None,later,"budget"
    return site,delayed,why


def transmit(ctx,mode,plan,facts,later,window,duration):
    """A service completion event may preempt the timer, never the initial vote."""
    site,delay,why=proposal(ctx,mode,plan,facts,later,window)
    if mode!="flexed" or site or why!="preserve":
        return site,delay,0.
    group=plan.next(facts,later)
    field=ctx.schema.name(group[0])
    ages=[r["duration"] for r in ctx.prices.prior["two_views"]
          if r["field"]==field and r["n"]==len(group)]
    if not ages or duration<=median(ages):
        return None,later,0.
    age=median(ages)
    site,delay,_=proposal(ctx,mode,plan,facts,later,replace(window,seconds=window.seconds-age),age)
    return site,delay,age


def simulate(ctx,mode,bits,scale=1.,*,failed=0):
    """A deterministic event time, with well-formed replies or one forced timeout.

    One in-flight request. No serial planner cost after the common opening.
    Historical choices are actual decision calls. Decision time is reported
    separately as a sensitivity bound for identical schedules.
    """
    if mode not in (*POLICIES,"next_front") or len(bits)!=4 or ctx.plan.collective and not any(bits):
        raise ValueError("Unregistered policy or branch")
    if mode=="joint_fronts" and not ctx.scope.combine:
        raise ValueError("Grouping prohibited")
    plan=replace(ctx.plan,batch=True) if mode=="joint_fronts" else ctx.plan
    prices=ctx.prices
    opt=ctx.policy
    shot=median(prices.shots)
    chosen={}
    # Fixed deferral is a schedule in its own right. Even if the first
    # in-flight action cannot be certified, the baseline keeps that schedule.
    later=bool(mode=="later" and ctx.scope.defer and plan.delay and not plan.collective and not plan.batch)
    elapsed=ctx.opening
    work=0.
    overlap=0.
    calls=1
    at="H"
    carried=None
    route=[]
    actions=[]
    support=[]
    direct=0
    wasted=0
    duty=0.
    first_detail=None
    def fly(start,end):
        if (start,end) in ctx.closed_direct:
            # A released close-up has a previously observed front. Give
            # all schedules the same physical detour in the closed-edge test.
            via=opposite(end)
            if (end not in plan.follow or via not in chosen or via==start
                    or (start,via) in ctx.closed_direct or (via,end) in ctx.closed_direct):
                raise ValueError("Unwitnessed detour")
            return prices.travel(start,via)+prices.travel(via,end)
        return prices.travel(start,end)
    def step(pending=False):
        return Window(at,ctx.deadline-elapsed,ctx.motion-work,ctx.requests-calls,pending)
    def row(ok):
        return dict(passed=ok,restricted_s=round(elapsed if ok else ctx.deadline,6),
                    elapsed_s=round(elapsed,6),calls=calls,roles=tuple(support),flight=round(work,6),
                    overlap=round(overlap,6),moved=direct,later=later,wasted=wasted,
                    bound_s=round(max(0,calls-1)*opt["compute_ms"]/1000.,6),
                    order=" ".join(route),actions=actions,delivered=len(chosen) if ok else 0,
                    detail_start=first_detail,detail_only_s=round(duty,6),
                    grouped_detail_break_even_s=round(duty,6) if ok and sum(bits)>1 and plan.batch else None)
    if failed==1:
        elapsed=45.
        return row(False)
    # Compare first-read width only after the first actual shutter.
    at=carried=plan.order[0]
    work+=fly("H",at)
    elapsed+=work+shot
    if mode=="flexed":
        first=first_batch(plan,step(),ctx.schema,prices,opt,ctx.scope)
        if first["why"]=="calculation-limit":
            raise RuntimeError("Unstable control timing")
        if first["changed"]:
            plan=replace(plan,batch=first["selected"]=="together")
    while True:
        group=plan.next(chosen,later)
        if not group:
            break
        if len(route)>=8 or not all(released(plan,chosen,k) for k in group):
            raise ValueError("Unreleased branch or loop")
        if group[0].startswith("D") and first_detail is None:
            first_detail=elapsed
        for k in group:
            if carried:
                if k!=carried or k!=at:
                    raise ValueError("Lost earlier action")
                carried=None
            else:
                flight=fly(at,k)
                work+=flight
                elapsed+=flight+shot
                at=k
            if k in route:
                raise ValueError("Revisited source")
            route.append(k)
        window=step(True)
        proof=certificate(plan,chosen,later,window,prices.goals,opt)
        if not proof["ok"]:
            raise ValueError(("Ordinary continuation not certified",mode,proof))
        name=ctx.schema.name(group[0])
        duration=scale*ctx.clock[(name,len(group))]
        if not 0<duration<45:
            raise ValueError("Invalid clock")
        calls+=1
        support.append((name,len(group)))
        if calls==failed:
            duration=45.
        target,new_later,age=transmit(ctx,mode,plan,chosen,later,window,duration)
        actions.append(dict(job=group,visible=dict(chosen),site=target,postpone=new_later,age=age))
        elapsed+=duration
        if group[0].startswith("D"):
            duty+=duration
        if target:
            direct+=1
            later=new_later
            flight=fly(at,target)
            work+=flight
            active=duration-age
            # The camera only starts if the service has not returned on arrival.
            now=flight+(shot if flight<active else 0.)
            gain=min(now,active)
            overlap+=gain
            elapsed+=now-gain
            if group[0].startswith("D") and target.startswith("D"):
                duty-=gain
        if calls==failed:
            return row(False)
        # Sealed or hypothetical feedback is visible only here.
        for k in group:
            chosen[k]=bits[FRONTS.index(k)] if k in FRONTS else "read"
        if plan.collective and not set(FRONTS)<=set(chosen):
            raise ValueError("Collective service changed")
        if target:
            after=plan.next(chosen,later)
            if after and after[0]==target:
                at=target
                carried=target
                if flight>=active:
                    elapsed+=shot
            else:
                reaction="restore"
                mode_after=ctx.policy.get("resolved_timing")
                if (mode_after in ("direct","adaptive") and len(after)==1 and not later):
                    from research.flexed_v8.receipt_choice import reconsider
                    decision=reconsider(plan,chosen,at,replace(step(),at=target),prices,opt,
                         direct=((target,after[0]) not in ctx.closed_direct and
                                 distance(prices.goals[target],prices.goals[after[0]])<=opt["leg_span"]),
                         defer=mode_after=="adaptive" and ctx.scope.defer)
                    if decision["why"]=="calculation-limit":
                        raise RuntimeError("Unstable return-boundary timing")
                    reaction=decision["selected"]
                    actions[-1]["post_return"]=reaction
                if reaction=="postpone":
                    at=carried=target
                    later=True
                    if flight>=active:
                        elapsed+=shot
                elif reaction=="direct":
                    wasted+=1
                    at=target
                else:
                    restore=fly(target,at)
                    wasted+=1
                    work+=restore
                    elapsed+=restore
    leg=fly(at,"H")
    elapsed+=leg
    work+=leg
    expected=set(FRONTS)|{opposite(k) for k,on in zip(FRONTS,bits) if on}
    if (set(chosen)!=expected or set(route)!=expected or carried or elapsed>ctx.deadline
            or work>ctx.motion or calls>ctx.requests):
        raise ValueError("Incomplete delivery or budget overrun")
    route.append("H")
    return row(True)

def exhaustive(ctx,rate):
    results=[]
    prefixes={}
    for bits in masks(ctx.plan.collective):
        score={}
        for mode in POLICIES:
            out=simulate(ctx,mode,bits,rate)
            for a in out["actions"]:
                key=(mode,a["job"],tuple(a["visible"].items()))
                value=(a["site"],a["postpone"],a["age"])
                if prefixes.setdefault(key,value)!=value:
                    raise ValueError("Indistinguishable histories led to different actions")
            score[mode]=out
        if ctx.plan.collective and any(score[q]["order"]!=score["known_next"]["order"] or
               score[q]["restricted_s"]!=score["known_next"]["restricted_s"]
               for q in ("later","flexed","joint_fronts")):
            raise ValueError("Known second task inconsistent with asynchronous control")
        results.append(dict(bits="".join(str(int(v)) for v in bits),runs=score))
    return results


def tabulate(rows):
    total={}
    for mode in POLICIES:
        part=[r["runs"][mode] for r in rows]
        diff=[q["restricted_s"]-r["runs"]["flexed"]["restricted_s"] for q,r in zip(part,rows)]
        # Position shock. A failure at service k applies to every plan
        # which actually needs a kth call. It cannot affect an earlier
        # causal decision, and never changes a preceding prefix to success.
        shock=[sum(r["calls"]>=k for r in part) for k in range(1,10)]
        total[mode]=dict(n=len(rows),seconds=mean(q["restricted_s"] for q in part),
          calls=mean(q["calls"] for q in part),overlap=mean(q["overlap"] for q in part),
          failed_if_timeout_at=shock,flexed_faster=sum(d>1e-5 for d in diff),
          tied=sum(abs(d)<=1e-5 for d in diff),flexed_slower=sum(d< -1e-5 for d in diff),
          moved=sum(q["moved"] for q in part),returned_empty=sum(q["wasted"] for q in part),
          net_difference=mean(diff),worst_for_flexed=min(diff),best_for_flexed=max(diff),
          extra_quote_ceiling_s=max(q["bound_s"] for q in part) if mode=="flexed" else 0.)
    return total


def evaluate():
    book={}
    for n in PLANS:
        ctx=fixture(n)
        summary=[]
        for rate in RATES:
            rows=exhaustive(ctx,rate)
            totals=tabulate(rows)
            summary.append(dict(rate=rate,summary=totals,rows=rows))
            print(n,rate,"s",*[round(totals[k]["seconds"],3)for k in POLICIES],
                  "flexed faster/tied/slower than known",*[totals["known_next"][k] for k in
                  ("flexed_faster","tied","flexed_slower")])
        book[str(n)]=summary
    return book


if __name__=="__main__":
    cmd=ArgumentParser()
    cmd.add_argument("--write",type=Path)
    cmd.add_argument("--audit",type=Path)
    args=cmd.parse_args()
    if args.audit and args.write:
        raise ValueError("Separate audit and export required")
    result=evaluate()
    if args.write:
        write(args.write,result)
    if args.audit:
        import json
        if read(args.audit)!=json.loads(json.dumps(result)):
            raise ValueError("Control reconstruction differs")
