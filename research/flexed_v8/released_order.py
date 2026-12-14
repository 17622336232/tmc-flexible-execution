"""Compare two just-released work orders, including the cost of getting home.

Only the next action can change. The ordinary controller still sees the
actual position, new exposure, prior observations and both pending IDs.
No planned flight supplies permission to visit or read either cabinet.
"""
from math import isfinite
from time import monotonic,perf_counter

from .inbound import hops
from .mobile import State,distance,shell


NOTICE="""
如果同意在全部正面判断回来且还欠两项已获准近拍时调整两项先后，可在首次 work 附加
"on_order":"any_released"。仍须逐项读号。工作要求固定先后时请勿授权。可用 on_order 为 cancel
撤回，或在 action 中给 immediate 为 true。本项与延后回访的 on_owed 分开，须同时允许才会调整。
"""


def capacity(s,first,opt):
    """A serial fallback witness with up to three local omissions and an H report.

    No credit for any service overlap. A missed reading is re-exposed
    in place. Every later speculative departure needs its own new proof.
    """
    due=s.work()
    if (not s.shutter or s.age!=0 or s.at not in s.order or len(due)!=2 or first not in due
            or len(set(s.order))!=len(s.order) or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(not k.startswith("D") or s.facts.get(shell(k)) is not True for k in due)
            or any(not isfinite(v) or v<0 for v in (s.remaining,s.sends,s.motion_left))):
        return dict(ok=False,why="unresolved")
    second=next(k for k in due if k!=first)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    legs=hops(s.at,first)+hops(first,second)
    sends=2+3+1
    motion=legs*m+h
    seconds=motion+sends*(p+a+2*c)+(legs+2)*c
    why=("requests" if sends>s.sends else "motion" if motion>=s.motion_left else
         "time" if seconds>=s.remaining else "covered")
    return dict(ok=why=="covered",why=why,order=[first,second],legs=legs,motion=motion,sends=sends,seconds=seconds)


def prices(state,target,alternative,history,fee,goals):
    """Movement-only stress with identical two reading times across orders.

    Give the suggested order all its inter-ID transfer free, and pay
    the other one in full. Use complete returns, including their waypoints.
    A composed transfer is an explicit transport assumption, never a proof
    that a future map will admit a route. Motion checks are separate.
    """
    n=len(state.order)
    rows=history.get("release_routes",{}).get(str(n),{})
    def edge(a,b):
        r=rows.get(a+">"+b)
        if (r and r["groups"]>=2 and not r.get("failed")
                and all(isfinite(r[k]) and r[k]>0 for k in ("min","max")) and r["min"]<=r["max"]):
            return r
    approach=edge(state.at,target)
    basis="direct"
    if not approach:
        # Sparse suggested first move only. Give it twice the fastest
        # measured effective speed across the supported earlier front moves.
        # This is a stress extrapolation, not a physical speed bound.
        raw=rows.get(state.at+">"+target,{})
        speeds=[]
        for a in state.order:
            for b in state.order:
                leg=edge(a,b)
                if leg:
                    speeds.append(distance(goals[a],goals[b])/leg["min"])
        if history.get("sparse_return_stress") and raw.get("groups") and not raw.get("failed") and speeds and max(speeds)>0:
            approach=dict(min=min(raw["min"],distance(goals[state.at],goals[target])/(2*max(speeds))))
            basis="twice-fastest-front"
    base=approach,edge(alternative,"H")
    trial=edge(state.at,alternative),edge(target,"H")
    if not all(base+trial):
        return dict(why="unsupported-endpoints")
    direct=edge(alternative,target)
    possibilities=[]
    if direct:
        possibilities.append((direct["max"],"observed"))
    gap=lambda a,b:abs(int(a[1:])-int(b[1:]))
    for k in state.order:
        if max(gap(alternative,k),gap(k,target))>=gap(alternative,target):
            continue
        first=edge(alternative,k)
        last=edge(k,target)
        if first and last:
            possibilities.append((first["max"]+last["max"],"composed@"+k))
    if not possibilities:
        return dict(why="unsupported-transfer")
    if rows.get(alternative+">"+target,{}).get("failed"):
        return dict(why="failed-transfer")
    cost,source=max(possibilities)
    cheap=sum(q["min"] for q in base)
    dear=sum(q["max"] for q in trial)+cost
    # The error model is common to these same two, separately judged
    # images. Expose the adverse differential risk that erases the gain.
    gain=cheap-dear-fee
    return dict(why="measured",suggested_floor=cheap,candidate_stress=dear,transfer=cost,
                source=source,inter_observed=bool(direct),gain=gain,basis=basis,approach_floor=approach["min"],
                break_even_extra_failure=max(0.,gain)/max(1.,state.remaining))


def choose(state,target,goals,history,opt,mode):
    start=perf_counter()
    due=state.work()
    decision=dict(selected=target,suggested=target,due=due,why="not-a-choice")
    if len(due)==2 and target in due and all(k.startswith("D") for k in due):
        near=min(due,key=lambda k:(distance(goals[state.at],goals[k]),k!=target))
        decision.update(nearest=near,why="already-near")
        if near!=target:
            proof=capacity(state,near,opt)
            decision.update(proof=proof,why=proof["why"])
            if proof["ok"] and mode in ("without-history","prefetch"):
                decision.update(selected=near,why="nearest")
            elif proof["ok"] and mode=="flexed":
                price=prices(state,target,near,dict(history,sparse_return_stress=bool(opt.get("sparse_return_stress"))),
                             opt["compute_ms"]/1000.,goals)
                decision.update(price=price,why=price["why"])
                if price["why"]=="measured" and price["gain"]>opt["margin"]:
                    decision.update(selected=near,why="end-to-end")
    decision["compute_s"]=perf_counter()-start
    if decision["compute_s"]>opt["compute_ms"]/1000.:
        decision.update(selected=target,why="calculation-limit")
    return decision


def delegated(prior,current,ledger,action,reply,at,goal,now,*,many=False):
    """A previous explicit grant and an unchanged, completed survey are required."""
    return bool(prior.on_order and current.on_order and prior.on_owed and current.on_owed
        and prior.order==current.order==ledger.offer and set(prior.order)==set(ledger.sites)
        and at in ledger.sites and not ledger.conflict and not ledger.violations
        and not reply.get("report") and action.get("type")=="move"
        and set(action)<=set(("type","goal","immediate")) and action.get("immediate",False) is False
        and all(type(ledger.facts.get(k)) is bool for k in ledger.sites)
        and (len(ledger.outstanding)==2 or many and 3<=len(ledger.outstanding)<=6)
        and goal in {v.name for v in ledger.outstanding}
        and all(v.name.startswith("D") and ledger.permits(v.name)
                and 0<=ledger.released.get(shell(v.name),-1)<=now for v in ledger.outstanding))


def release(loop,model,prior,reply,at,goal,src):
    """Offer exactly one new action after the last survey receipt."""
    r,ledger=loop.robot,loop.ledger
    action=reply["action"]
    start=perf_counter()
    many=(len(ledger.outstanding)>2 and getattr(r,"many_order",False)
          and loop.options.get("many_order") and not loop.options.get("disable_many_order"))
    def live():
        return delegated(prior,r.intent,ledger,action,reply,at,goal,monotonic(),many=many)
    if (loop.method=="common" or not at.startswith("S") or r.active()!=at
            or not live()
            or ledger.rows[at]["evidence_image_id"]!=src or not r.fresh()
            or r.scene["catalog"]["scene_conditions"].get("dynamic") is not False
            or loop.sweep or loop.held or loop.front_repairs or loop.repair_front or loop.retained
            or loop.recovery_due or loop.ids.debt or loop.ids.active or loop.ask_held or loop.standby):
        return None
    def actual():
        return State(ledger.offer,ledger.facts,at,0.,r.execution_deadline_monotonic-monotonic(),
                     model.request_budget.limit-model.calls,0,r.motion_limit-r.flight.motion)
    state=actual()
    if many:
        from .many_released import choose as reorder,booking,available
        if len(available(state))!=len(ledger.outstanding):
            return None
        mode="without-history" if loop.options.get("nearest_only") else loop.policy_method
        d=reorder(state,goal,r.flight.goals,r.costs.prior,loop.options,mode)
        d["expanded"]=True
    elif loop.options.get("uniform_pair_policy") and loop.options.get("price_future_order"):
        # Reuse the same two-read comparison at the nominal last pose
        # and after a licensed provisional leg. Same grants and budgets.
        from .landed_order import choose as pair
        mode="nearest" if loop.options.get("nearest_only") else loop.policy_method
        d=pair(state,goal,r.flight.goals,r.costs.prior,loop.options,mode)
    else:
        d=choose(state,goal,r.flight.goals,r.costs.prior,loop.options,loop.policy_method)
    new=d["selected"]
    if new!=goal:
        admitted=r.single_leg(new)
        now=actual()
        certificate=booking(now,d["proof"]["order"],loop.options) if many else capacity(now,new,loop.options)
        if (not admitted or not r.fresh() or r.active()!=at or not live()
                or not certificate["ok"] or state.facts!=now.facts or state.order!=now.order
                or now.sends!=state.sends):
            d.update(selected=goal,why="not-admitted")
    d["compute_s"]=perf_counter()-start
    if d["compute_s"]>loop.options["compute_ms"]/1000.:
        d.update(selected=goal,why="calculation-limit")
    r.log("released-order",step=loop.step,at=at,sources={v.name:ledger.rows[shell(v.name)]["evidence_image_id"]
         for v in ledger.outstanding},**d)
    if d["selected"]==goal:
        return None
    loop.protected=3
    loop.survey_tail=loop.survey_tail.union(d["due"])
    return d["selected"]
def protect(state,choice,repairs,opt):
    """Conserve paid omissions if a later policy wants to leave a D read.

    Even a direct admission implies no direct reverse clearance. Pay both
    possible reverse and forward journeys plus local retries. No credit for
    a held shutter. The already running question is not counted twice.
    """
    from .transit import ready
    target=choice.get("target")
    if not repairs or choice["selected"]=="wait" or not ready(state,target):
        return choice
    start=perf_counter()
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    forward=hops(state.at,target)
    reverse=hops(target,state.at)
    legs=2*forward+reverse
    seconds=(max(0.,a-state.age,forward*(m+c)+p+c)+c
              +(forward+reverse)*(m+c)+(repairs+1)*(p+a+2*c)+h+p+a+2*c)
    proof=dict(choice.get("proof") or {})
    for k,v in (("seconds",seconds),("sends",repairs+2),("motion",legs*m+h)):
        proof[k]=max(v,proof.get(k) or 0.)
    proof["retained_repairs"]=repairs
    duration=choice.get("compute_s",0.)+perf_counter()-start
    if (proof["seconds"]>=state.remaining or proof["motion"]>=state.motion_left or
            proof["sends"]>state.sends or duration>opt["compute_ms"]/1000.):
        proof.update(ok=False,why="retained-repairs")
        return dict(choice,proof=proof,selected="wait",why="joint-retained-repairs",compute_s=duration)
    return dict(choice,proof=proof,compute_s=duration)
