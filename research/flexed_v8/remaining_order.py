"""After an accepted detail, compare the two remaining reads through home.

Only the next movement is substituted, never a sensor result or a future
authorization. Earlier activation at an S site is a separate intervention.
The signed controller response still supplies the facts and the default.
"""
from itertools import permutations
from math import isfinite
from time import monotonic,perf_counter

from .arrival import first_observed,matches
from .inbound import hops
from .mobile import State,detail,distance,shell
from .many_released import pricing
from .service_band import envelope


def targets(s):
    if (not s.shutter or s.age!=0 or not s.order or len(s.order)>6
            or set(s.order)!={"S%d"%(i+1) for i in range(len(s.order))}
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or type(s.sends) is not int or s.sends<0
            or not all(isfinite(x) and x>0 for x in (s.remaining,s.motion_left))):
        return ()
    released={detail(k) for k in s.order if s.facts[k]}
    done=set(s.facts)-set(s.order)
    if (not done<=released or s.at not in done or len(released-done)!=2
            or any(type(s.facts[k]) is not str or not s.facts[k].strip() for k in done)):
        return ()
    return tuple(s.work())


def reserve(s,opt):
    """Both possible orders, without concurrency, three repairs and submit."""
    due=targets(s)
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if not due or not all(isfinite(x) and x>0 for x in (m,p,a,h,c)):
        return dict(ok=False,why="unresolved")
    branches=[]
    sends=len(due)+4
    for x,y in permutations(due):
        n=hops(s.at,x)+hops(x,y)
        branches.append(dict(order=[x,y],legs=n,motion=n*m+h,
                    seconds=n*(m+c)+sends*(a+p+2*c)+h+2*c))
    time=max(b["seconds"] for b in branches)
    flight=max(b["motion"] for b in branches)
    why=("requests" if s.sends<sends else "motion" if s.motion_left<=flight else
         "time" if s.remaining<=time else "covered")
    return dict(ok=why=="covered",why=why,branches=branches,sends=sends,
                motion=flight,seconds=time,repairs=3,extra_confirmation=True)


def common_window(h,left,right,opt,band,photos):
    """Bound the first-read *difference*, not the two independent totals.

    Matched clock by slot. For a common service t, overlap is min(t, w)
    for a committed window of length w. A later departure by d can lose
    at most d more. Bound the difference even for unseen t. A missing
    continuation, uncredited movement, interruption or one entire lost
    layout receives the full service penalty. This is conditional on
    transfer of action opportunities by leg class, not a guarantee.
    """
    from collections import defaultdict
    from statistics import mean
    edges=h.get("tail_transfers",{})
    pair=[edges.get(a+">"+b) for a,b in ((left,right),(right,left))]
    if any(not x or not isfinite(x["seconds"]) or not 0<x["seconds"]<=opt["move_bound"]
           or type(x["legs"]) is not int or x["legs"]<=0 for x in pair):
        return None
    direct=pair[0]["legs"]==1
    if direct!=(pair[1]["legs"]==1):
        return None
    kind="direct" if direct else "via"
    active=defaultdict(list)
    counts=defaultdict(int)
    times=[]
    seen=set()
    for v in h.get("tail_windows",()):
        key=v["group"],v["arm"],v["call"]
        t=v["service_s"]
        if (key in seen or not all(key) or type(key[-1]) is not int or key[-1]<2
                or v["images"] not in (3,4) or v["kind"] not in ("direct","via")
                or v["status"] not in ("used","timeout","network_error","uncredited")
                or not isfinite(t) or not 0<t<=opt["service_bound"]):
            return None
        seen.add(key)
        if v["kind"]!=kind:
            continue
        ok=v["status"]=="used"
        d=v["onset_s"]
        if ok and (not v["launched"] or v["actual"]!=kind
                or type(d) not in (int,float) or not 0<=d<t):
            return None
        counts[v["status"]]+=1
        active[key[0]].append(int(ok))
        if ok:
            times.append(d)
    if sum(any(v) for v in active.values())<max(3,opt["min_rows"]):
        return None
    # One prior workload is one vote, irrespective of how many arms ran.
    # Hold back the most favorable vote and replace it by no usable action.
    availability=[mean(x) for x in active.values()]
    q=(sum(availability)-max(availability))/len(availability)
    head=pair[0]["seconds"]+(photos[1] if direct else 0.)
    next_head=pair[1]["seconds"]+(photos[0] if direct else 0.)
    late=max(times)+opt["compute_ms"]/1000.
    gap=max(0.,head-next_head)+late
    lost=band["high_s"]
    return dict(groups=len(availability),counts=dict(counts),attachment_scope="3 or 4, physical opportunity only",
                kind=kind,availability=q,launch_loss_s=late,matched_loss_s=gap,
                reference_s=head,proposal_s=next_head,one_sided_s=lost,
                cost_s=q*min(lost,gap)+(1.-q)*lost)


def price(s,goal,alternate,h,goals,opt):
    """Conservative conditional comparison of two complete single-read orders.

    Give the reference its fastest measured body and cameras. Charge the
    alternative its slowest measured body and slowest cameras. In the absence
    of matched windows only the reference overlaps. The last read cancels
    under a common terminal clock. Stress any additional failure risk
    separately at the full remaining time. All six directions must have
    positive past support. No projection confers live passage.
    """
    due=targets(s)
    if not due or {goal,alternate}!=set(due):
        return dict(why="not-a-pair")
    table=h.get("release_routes",{}).get(str(len(s.order)),{})
    band=envelope(h,opt)
    data=pricing(s,h,goals,opt)
    if not data or not band:
        return dict(why="insufficient-service")
    edges,_,photos,loss,_=data
    def body(x,y,index):
        values=[]
        for u,v in ((s.at,x),(x,y),(y,"H")):
            raw=table.get(u+">"+v,{})
            if (not raw.get("groups") or raw["groups"]<1 or raw.get("failed")!=0
                    or not 0<raw["min"]<=raw["max"] or not isfinite(raw["max"])):
                return None
            e=edges(u,v)
            if not e or not e[index]:
                return None
            values.append(e[index])
        return dict(legs=values,shutters=2*photos[index],seconds=sum(values)+2*photos[index])
    base=body(goal,alternate,0)
    proposed=body(alternate,goal,1)
    if not base or not proposed:
        return dict(why="unverified-direction")
    rho=opt.get("ordering_extra_risk",0.)
    if type(rho) not in (int,float) or not 0<=rho<=1:
        return dict(why="invalid-extra-risk")
    prob=max(0.,1.-2*max(loss,band["stress_outage"]))
    saving=base["seconds"]-proposed["seconds"]
    fee=3*opt["compute_ms"]/1000.
    window=common_window(h,goal,alternate,opt,band,photos) if opt.get("match_return_windows") else None
    cost=window["cost_s"] if window else band["high_s"]
    conditional=saving-cost
    gross=conditional*prob if conditional>0. else conditional
    net=gross-fee-rho*s.remaining
    return dict(why="measured",reference=base,proposal=proposed,body_difference_s=saving,
           service_s=cost,window=window,uninterrupted=prob,fee_s=fee,extra_risk=rho,gain_s=net,
           extra_risk_margin=max(0.,(net-opt["margin"])/s.remaining),
           additional_wait_margin_s=max(0.,(net-opt["margin"])/prob) if prob>0. else 0.,
           assumption="Single reads. Matched clock per slot. Historical overlap availability when supported. "
                      "Equal interruption risk except the reported additional risk.")


def choose(s,goal,goals,h,opt,policy):
    begin=perf_counter()
    due=targets(s)
    d=dict(suggested=goal,selected=goal,due=due,why="not-a-pair")
    if goal not in due or not set((s.at,"H")+due)<=set(goals):
        return d
    other=next(k for k in due if k!=goal)
    proof=reserve(s,opt)
    nearest=min((goal,other),key=lambda k:distance(goals[s.at],goals[k]))
    far=max((goal,other),key=lambda k:distance(goals[k],goals["H"]))
    def path(x,y):
        return sum(distance(goals[u],goals[v]) for u,v in ((s.at,x),(x,y),(y,"H")))
    shortest=other if path(other,goal)<path(goal,other) else goal
    rules={"without-history":nearest,"prefetch":nearest,"nearest":nearest,
           "home-last":far,"shortest":shortest}
    d.update(proof=proof,nearest=nearest,shortest=shortest,home_last=far,why=proof["why"])
    if proof["ok"] and policy in rules:
        d.update(why=policy,selected=rules[policy])
    elif proof["ok"] and policy=="flexed":
        quote=price(s,goal,other,h,goals,opt)
        d.update(price=quote,why=quote["why"])
        if quote["why"]=="measured":
            d.update(why="retain")
            if quote["gain_s"]>opt["margin"]:
                d.update(why="complete-return",selected=other)
    d["compute_s"]=perf_counter()-begin
    if d["compute_s"]>opt["compute_ms"]/1000.:
        d.update(selected=goal,why="calculation-limit")
    return d


def recovery(s,goal,selected,via,opt):
    """Reserve the real first waypoint, any subsequent legal stops and undo.

    A front waypoint on this 2 m grid must reduce the integer gap to the
    target. From the first admitted waypoint with gap g, reaching a later
    one with gap j costs at most g-j more commands. No availability of
    the reverse arc is assumed. Include its full serial hop allowance.
    """
    base=reserve(s,opt)
    due=targets(s)
    if (not base["ok"] or selected==goal or set(due)!={goal,selected} or
            (via is not None and via not in s.order)):
        return dict(ok=False,why="invalid-fallback")
    def gap(k):
        return abs(int(k[1:])-int(selected[1:]))
    if via is None:
        return dict(base,restore=[],first_leg="direct")
    if gap(via)>=gap(s.at):
        return dict(ok=False,why="no-strict-progress")
    m,c=opt["move_bound"],opt["check_bound"]
    ordinary=next(v for v in base["branches"] if v["order"][0]==goal)
    paths=[]
    for k in s.order:
        if k!=via and gap(k)>=gap(via):
            continue
        taken=1+gap(via)-gap(k)
        back=hops(k,s.at)
        paths.append(dict(site=k,consumed=taken,undo=back,legs=ordinary["legs"]+taken+back,
                     motion=ordinary["motion"]+(taken+back)*m,
                     seconds=ordinary["seconds"]+(taken+back)*(m+c)))
    motion=max([base["motion"]]+[v["motion"] for v in paths])
    seconds=max([base["seconds"]]+[v["seconds"] for v in paths])
    why=("motion" if motion>=s.motion_left else "time" if seconds>=s.remaining else "covered")
    return dict(base,ok=why=="covered",why=why,seconds=seconds,motion=motion,
                restore=paths,first_leg=via)


def follow(loop,original,goal,selected,via,proof,valid):
    """Advance only confirmed legs. Map refusal while stationary is reversible.

    No unconfirmed movement is converted into a map refusal. An uncertain
    pose, changed evidence, denied restoration or actual actuator failure
    terminates this attempt. There is no exposure or extra request en route.
    """
    r=loop.robot
    f=r.flight
    start=original.at
    opt=loop.options
    def paid(legs,where):
        if (not valid(original,where) or loop.model.request_budget.limit-loop.model.calls!=original.sends
                or not r.ledger.permits(selected) or not r.ledger.permits(goal)
                or not r.ledger.permits(start)):
            return False
        m,c=opt["move_bound"],opt["check_bound"]
        return (proof["motion"]-legs*m<r.motion_limit-f.motion
                and proof["seconds"]-legs*(m+c)<r.execution_deadline_monotonic-monotonic())
    pos=start
    used=0
    remaining=dict(f.visited)
    while via:
        site,pose=via
        options=[p for p in proof["restore"] if p["site"]==site and used+1<=p["consumed"]]
        if (not options or remaining.get(site)!=pose or f.visited.get(site)!=pose
                or not matches(dict(position=pose,yaw=pose["yaw"]),f.goals[site])
                or not paid(used,pos)):
            if not used and valid(original,start):
                r.log("remaining-order-declined",step=loop.step,reason="recheck")
                return False
            raise RuntimeError("Loss of a reserved follow-up or confirmed position")
        remaining.pop(site)
        mark=monotonic()
        f.move(site,single=True,waypoint=pose)
        used+=1
        if not paid(used,site):
            raise RuntimeError("Unverified progress on optional movement")
        r.costs.update(pos,site,monotonic()-mark)
        pos=site
        r.log("remaining-order-waypoint",step=loop.step,via=site,selected=selected)
        sample=r.snapshot()
        tick=perf_counter()
        try:
            via=first_observed(dict(sample["position"],yaw=sample["yaw"]),f.goals[selected],
                               remaining,f.platform.check_goal)
            refused=False
        except (ValueError,RuntimeError):
            refused=True
        elapsed=perf_counter()-tick
        r.log("remaining-order-check",step=loop.step,via=site,compute_s=elapsed,refused=refused)
        if refused or elapsed>opt["compute_ms"]/1000.:
            if not paid(used,pos):
                raise RuntimeError("No verified fallback from the reached waypoint")
            r.log("remaining-order-undo",step=loop.step,via=pos,at=start,original=goal)
            r.move(start)
            owed=next(v for v in proof["branches"] if v["order"][0]==goal)
            if (not valid(original,start) or proof["sends"]>loop.model.request_budget.limit-loop.model.calls
                    or owed["seconds"]>=r.execution_deadline_monotonic-monotonic()
                    or owed["motion"]>=r.motion_limit-f.motion):
                raise RuntimeError("Did not restore the original request")
            r.log("remaining-order-restored",step=loop.step,at=start,original=goal)
            return False
    if not paid(used,pos):
        if not used and valid(original,start):
            r.log("remaining-order-declined",step=loop.step,reason="credit")
            return False
        raise RuntimeError("Unverified optional destination")
    r.move(selected,single=True)
    if not valid(original,selected):
        raise RuntimeError("Unverified arrival after reordering")
    r.log("remaining-order-arrived",step=loop.step,origin=start,site=selected,original=goal)
    return True


def offer(loop,model,prior,reply,at,goal,data):
    """Called only with no provisional flight, debt or committed observation.

    The public first-step check does not assume future line of sight. The
    original actuator retains each later map, movement and evidence check.
    """
    began=perf_counter()
    r=loop.robot
    ledger=r.ledger
    opt=loop.options
    flight=r.flight
    if (not opt.get("revisit_order") or not opt.get("many_order") or opt.get("disable_many_order")
            or loop.method=="common" or not r.many_order or not at.startswith("D")
            or not isinstance(data,dict) or any(data.get(k) for k in
                ("pending_details","pending_surveys","pending_recheck","question_photos"))
            or data.get("geometry",{}).get("station")!=at
            or data.get("scene_conditions",{}).get("dynamic") is not False
            or not data.get("current_image_id") or loop.step!=model.calls):
        return None
    action=reply.get("action") or {}
    if (action.get("type")!="move" or set(action)-{"type","goal","immediate"}
            or action.get("immediate",False) is not False or reply.get("report")
            or r.resolve(action.get("goal"))!=goal or not prior.on_order or not prior.on_owed):
        return None
    def snapshot():
        return State(ledger.offer,ledger.facts,at,0.,r.execution_deadline_monotonic-monotonic(),
                     model.request_budget.limit-model.calls,0,r.motion_limit-flight.motion)

    def valid(state,where=at):
        due=targets(state)
        t=monotonic()
        return (goal in due and r.active()==where and r.fresh() and r.intent==prior and
            state.order==prior.order==ledger.offer and set(ledger.sites)==set(state.order)
            and not ledger.conflict and not ledger.violations and ledger.facts==state.facts
            and ledger.rows.get(at,{}).get("evidence_image_id")==data["current_image_id"]
            and all(ledger.permits(k) and 0<=ledger.released.get(shell(k),-1)<=t for k in due+(at,))
            and not any(frame["key"] in due for frame in flight.frames.values())
            and r.scene["catalog"]["scene_conditions"].get("dynamic") is False
            and not (loop.sweep or loop.held or loop.front_repairs or loop.retained or loop.repair_front
                     or loop.recovery_due or loop.ids.debt or loop.ids.active or loop.ids.book or loop.ids.suffix
                     or loop.ask_held or loop.standby or loop.protected>3)
            and matches(r.snapshot(),flight.goals[where]))

    state=snapshot()
    if not valid(state):
        return None
    policy="nearest" if opt.get("nearest_only") else loop.policy_method
    d=choose(state,goal,flight.goals,r.costs.prior,opt,policy)
    proposed=d["selected"]
    if proposed!=goal:
        obs=r.snapshot()
        try:
            via=first_observed(dict(obs["position"],yaw=obs["yaw"]),flight.goals[proposed],
                               flight.visited,flight.platform.check_goal)
            admitted=not via or (via[0] in state.order and via[0] in state.facts
                             and flight.visited.get(via[0])==via[1]
                             and matches(dict(position=via[1],yaw=via[1]["yaw"]),flight.goals[via[0]]))
            d["first_leg"]=via[0] if via else "direct"
        except (ValueError,RuntimeError,KeyError):
            admitted=False
        now=snapshot()
        if admitted:
            d["proof"]=recovery(state,goal,proposed,via[0] if via else None,opt)
        if (not admitted or not d["proof"]["ok"] or d["proof"]["motion"]>=now.motion_left
                or d["proof"]["seconds"]>=now.remaining or now.order!=state.order or now.facts!=state.facts or now.sends!=state.sends
                or not valid(now) or not reserve(now,opt)["ok"]):
            d.update(selected=goal,why="not-admitted")
    d["compute_s"]=perf_counter()-began
    if d["compute_s"]>opt["compute_ms"]/1000.:
        d.update(selected=goal,why="calculation-limit")
    r.log("remaining-order",at=at,step=loop.step,source=data["current_image_id"],
          releases={k:ledger.rows[shell(k)]["evidence_image_id"] for k in targets(state)},**d)
    if d["selected"]==goal:
        return None
    if not follow(loop,state,goal,proposed,via,d["proof"],valid):
        return None
    loop.protected=3
    loop.survey_tail=loop.survey_tail.union(d["due"])
    return d["selected"]
