"""Reconsider the first already released close-up after a complete survey.

An all-number grant is distinct from a two-number legacy grant. Never
read the incidence of a fixture or an unobserved field. No navigation
commands are emitted here. The ordinary action interface owns execution.
"""
from itertools import permutations
from math import isfinite
from time import perf_counter

from .inbound import hops
from .mobile import distance,detail

NOTICE="""
若同意在所有正面判断均返回、还欠两项或更多已确认裂纹的编号时调整近拍顺序，可在首次 work 中写
"on_order":"any_released"。仍需逐一近拍读号，按实际回包决定下一步。要求明确顺序时请勿授权。
可用 on_order 为 cancel 撤回，或在 action 中给 immediate 为 true。本项与延后回访的 on_owed 分开，须同时允许才会调整。
"""


def available(s):
    if (not s.shutter or s.age!=0. or len(s.order)!=6 or s.at!=s.order[-1]
            or s.order!=tuple("S%d"%i for i in range(1,7))
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(not isfinite(v) or v<0 for v in (s.remaining,s.motion_left,s.sends))):
        return ()
    issued={detail(k) for k in s.order if s.facts[k]}
    if any(k not in issued or not isinstance(v,str) or not v.strip()
            for k,v in s.facts.items() if k not in s.order):
        return ()
    return tuple(detail(k) for k in reversed(s.order) if detail(k) in issued and detail(k) not in s.facts)


def booking(s,order,opt):
    """Heavy serial reserve including three more readings and final report."""
    if not order or len(order)!=len(set(order)) or sorted(order)!=sorted(available(s)):
        return dict(ok=False,why="not-released")
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if any(not isfinite(v) or v<=0 for v in (m,p,a,h,c)):
        return dict(ok=False,why="invalid-parameters")
    count=sum(hops(x,y) for x,y in zip((s.at,)+tuple(order),order))
    if opt.get("cover_both_tails") and len(order)==3:
        alternate=(order[0],order[2],order[1])
        count=max(count,sum(hops(x,y) for x,y in zip((s.at,)+alternate,alternate)))
    sends=len(order)+4
    time=count*(m+c)+h+(p+a+2*c)*sends+2*c
    motion=count*m+h
    reason=("requests" if s.sends<sends else "motion" if s.motion_left<=motion else
            "time" if s.remaining<=time else "covered")
    return dict(ok=reason=="covered",why=reason,order=list(order),seconds=time,
                motion=motion,sends=sends,misses=3,extra_confirmation=True)


def simultaneous(cheap,dear,low,high,parallel):
    """Infimum of paired slot times over a shared service clock interval.

    Give the controller's candidate all the overlap with the next physical
    action. The alternative only receives it on admitted short transitions.
    """
    if not parallel:
        return max(0.,cheap-high)-dear
    return min(max(low,cheap)-max(low,dear),max(high,cheap)-max(high,dear))


def pricing(s,history,goals,opt):
    """Only completed earlier measurements. No claim of a physical bound."""
    routes=history.get("release_routes",{}).get(str(len(s.order)),{})
    photos=history.get("photos",())
    movement=[(r["meters"],r["seconds"]) for r in history.get("legs",()) if not r["returning"]]
    rows=[r for r in history.get("mobile",()) if r["role"]=="D" and not r["block"].endswith("/original")]
    finished=[r for r in rows if r["status"]=="complete"]
    failures=[r for r in rows if r["status"]!="complete"]
    if (not routes or len(movement)<opt["min_rows"] or len(photos)<opt["min_rows"]
            or len({v["block"].split("/")[0] for v in finished})<opt["min_rows"]
            or any(r["status"] not in ("timeout","network_error") for r in failures)
            or any(not isfinite(q) or q<=0 for q in photos)
            or any(not isfinite(q) or q<=0 for v in movement for q in v)
            or any(not isfinite(r["duration"]) or r["duration"]<=0 for r in rows)):
        return None
    minimum,maximum=min(r["duration"] for r in finished),max(r["duration"] for r in finished)
    loss=max(history.get("entry_outage",0.),len(failures)/len(rows))
    if not isfinite(loss) or not 0<=loss<=1:
        return None
    speed=max(d/t for d,t in movement)
    cached={}
    def edge(x,y):
        if (x,y) in cached:
            return cached[x,y]
        tag=x+">"+y
        current=routes.get(tag,{})
        if current.get("failed"):
            return None
        meters=distance(goals[x],goals[y])
        real=bool(current.get("groups",0)>0)
        lower=current["min"] if real else meters/speed
        upper=current["max"] if real else None
        if y!="H" and meters<=opt["leg_span"]:
            # A new short directed link may be estimated by legs of the same
            # length. Both shortest and longest observed times are retained.
            local=[t for d,t in movement if abs(d-meters)<=.20]
            if len(local)>=opt["min_rows"]:
                lower=min(lower,min(local)) if real else min(local)
                upper=max(upper or 0.,max(local))
        if (not isfinite(lower) or lower<=0 or upper is not None
                and (not isfinite(upper) or upper<lower)):
            return None
        result=(lower,upper,meters<=opt["leg_span"] and y!="H")
        cached[x,y]=result
        return result
    return edge,(minimum,maximum),(min(photos),max(photos)),loss,len(failures)

def flight_reserve(s,dest,opt,repairs=3):
    """Protect a pending ID before a direct flight or an observed adjacent turn.

    The running request consumed its slot. Assume the first reading may
    be lost after arrival, return to the old pose, reacquire and re-issue,
    then follow the same remaining order with local recoveries. No parallel
    credit for its successors. A non-adjacent map detour is not admitted.
    """
    owed=s.work()
    if (not s.shutter or type(repairs) is not int or not 0<=repairs<=3 or s.at not in owed
            or dest not in owed or dest==s.at or any(k[0]!="D" for k in owed)
            or any(type(s.facts.get(k)) is not bool for k in s.order)
            or any(not isfinite(v) or v<0 for v in (s.age,s.sends,s.remaining,s.motion_left))):
        return dict(ok=False,why="ineligible")
    m,p,a,h,c=(opt[k+"_bound"] for k in ("move","photo","service","home","check"))
    if not all(isfinite(v) and v>0 for v in (m,p,a,h,c)) or s.age>=a:
        return dict(ok=False,why="clock")
    steps=(s.at,dest)+tuple(k for k in owed if k not in (s.at,dest))
    # A greater jump is only allowed as a single admitted leg. An adjacent
    # close-up may also be reached in two admitted legs via its front.
    advance=2 if abs(int(s.at[1:])-int(dest[1:]))==1 else 1
    after=hops(dest,s.at)+sum(hops(x,y) for x,y in zip(steps,steps[1:]))
    sends=len(steps)+repairs
    time=max(a-s.age,advance*(m+c)+p+c)+c+after*(m+c)+sends*(p+a+2*c)+h+2*c
    flight=(advance+after)*m+h
    reason=("requests" if sends>s.sends else "motion" if flight>=s.motion_left else
            "time" if time>=s.remaining else "covered")
    return dict(ok=reason=="covered",why=reason,seconds=time,sends=sends,motion=flight,
                restores=repairs,steps=steps)


def protect(s,choice,repairs,opt):
    """At actual dispatch, an older one-retry witness is insufficient."""
    dest=choice.get("target")
    if (not repairs or choice["selected"]=="wait" or len(s.work())<3 or not dest
            or s.at not in s.work() or any(not k.startswith("D") for k in s.work())):
        return choice
    start=perf_counter()
    pay=flight_reserve(s,dest,opt,repairs)
    elapsed=choice["compute_s"]+perf_counter()-start
    if not pay["ok"] or elapsed>opt["compute_ms"]/1000.:
        return dict(choice,selected="wait",target=None,why="retained-order-repairs",
                    reservation=pay,compute_s=elapsed)
    proof=dict(choice["proof"])
    for k in ("seconds","sends","motion"):
        proof[k]=max(proof.get(k) or 0.,pay[k])
    return dict(choice,proof=proof,reservation=pay,compute_s=elapsed)


def approach_clock(s,order,history,opt,edge,photos):
    """Historical approach quote only. Never reduce a flight or dispatch reserve.

    Use an upper observed duration on an exact, well-supported local
    front-to-detail route. Do not infer a supported arrival from an
    unrelated move with a similar length. Later steps keep full charges.
    """
    if not opt.get("measured_approach") or not order or not s.at.startswith("S"):
        return None
    src=order[0]
    if hops(s.at,src)!=1 or not edge or not edge[2] or edge[1] is None:
        return None
    tag=s.at+">"+src
    record=history.get("release_routes",{}).get(str(len(s.order)),{}).get(tag,{})
    groups=record.get("groups",0)
    if (type(groups)!=int or groups<opt["min_rows"] or groups>record.get("n",0)
            or record.get("failed")!=0 or s.facts.get("S"+src[1:]) is not True):
        return None
    m,p,c=(opt[k+"_bound"] for k in ("move","photo","check"))
    travel,photo=edge[1],photos[1]
    if not (0<travel<=m and 0<photo<=p and 0<record["max"]<=travel):
        return None
    elapsed=travel+photo+3*c+opt["compute_ms"]/1000.
    if elapsed>=m+p+3*c:
        return None
    return dict(edge=tag,groups=groups,upper_movement_s=travel,upper_shutter_s=photo,
                forecast_s=elapsed,reserve_s=m+p+3*c,source="earlier-directed-route")


def forecast_credits(s,order,opt,*,approach=None):
    """Forecast gross time before each prospective overlap.

    The current approach may have a measured upper clock. Future actions
    still use the full serial reserve. The motion and call limits stay
    unchanged and the actual execution checks never consume this quote.

    A current exposure has no promised response; placeholders for earlier
    read IDs describe a successful suffix branch and are never ledger facts.
    """
    from dataclasses import replace
    m,p,a,c=(opt[k+"_bound"] for k in ("move","photo","service","check"))
    left=s
    checks=[]
    for i,(src,dst) in enumerate(zip(order,order[1:])):
        units=hops(left.at,src)
        charge=units*(m+c)+p+2*c
        if i==0 and approach:
            charge=approach["forecast_s"]
        ready=replace(left,at=src,remaining=left.remaining-charge,
                       motion_left=left.motion_left-units*m,sends=left.sends-1)
        checks.append(flight_reserve(ready,dst,opt))
        left=replace(ready,remaining=ready.remaining-a,facts={**ready.facts,src:"projected"})
    return tuple(v["ok"] for v in checks)



def estimate(s,suggested,order,history,goals,opt,*,withhold=()):
    """Require a gain against the most favorable ordering after GPT's choice.

    Evaluate a new one-step suggestion, not a forced rest of the mission.
    Single-field event model. The comparison is conditional on stable
    permissions, reachability and demand. Both plans pay for all reads.
    """
    priced=pricing(s,history,goals,opt)
    if not priced:
        return dict(why="no-history")
    edge,clocks,photos,outage,failed=priced
    def path(seq):
        return [edge(a,b) for a,b in zip((s.at,)+seq,seq+("H",))]
    trial=path(tuple(order))
    missing=[]
    transfers=[]
    for i,(x,y) in enumerate(zip((s.at,)+tuple(order),tuple(order)+("H",))):
        if trial[i] and trial[i][1] is not None:
            continue
        item=None
        if (trial[i] and opt.get("transfer_motion") and x.startswith("D") and y.startswith("D")):
            from .leg_transfer import estimate as price_missing
            item=price_missing(x,y,s.order,goals,history,opt)
        if item is not None and item["stress_s"] is not None and item["stress_s"]>=trial[i][0]:
            # The reference still has its previous favorable lower bound.
            trial[i]=(trial[i][0],item["stress_s"],False)
            transfers.append(item)
        else:
            missing.append(x+">"+y)
    if missing:
        return dict(why="unsupported-movement",missing=missing,transfers=transfers)
    if not trial[0][2]:
        return dict(why="not-local")
    quote=approach_clock(s,order,history,opt,trial[0],photos)
    requested=forecast_credits(s,order,opt,approach=quote)
    worst=forecast_credits(s,order,opt) if quote else requested
    credits=tuple(v and i not in withhold for i,v in enumerate(requested))
    best={}
    count=0
    band=None
    if opt.get("service_envelope") and not transfers:
        from .service_band import envelope,difference
        band=envelope(history,opt)
    # The old all-durations stress is logged even when the empirical
    # estimate is in use. No prospective map admission is inferred.
    memo={}
    def delta(cheap,dear,parallel):
        if not band:
            return simultaneous(cheap,dear,*clocks,parallel)
        key=(cheap,dear,parallel)
        if key not in memo:
            memo[key]=difference(cheap,dear,parallel,band)
        return memo[key]
    # A pending two-bay jump can require a map-specific detour. Favor
    # the suggestion with full overlap, but erase the competing overlap
    # on every such uncertain flight in another simultaneous stress.
    long_legs=tuple(abs(int(x[1:])-int(y[1:]))>1 for x,y in zip(order,order[1:]))
    for suffix in permutations(k for k in order if k!=suggested):
        seq=(suggested,)+suffix
        baseline=path(seq)
        if any(not q for q in baseline):
            return dict(why="unsupported-reference")
        start=sum(baseline[k][0]-trial[k][1] for k in (0,-1))+photos[0]-photos[1]
        previous=[u[0]+photos[0] for u in baseline[1:-1]]+[0.]
        by_id=dict(zip(seq,previous))
        proposed=[u[1]+photos[1] for u in trial[1:-1]]+[0.]
        flags=[u[2] and can for u,can in zip(trial[1:-1],credits)]+[True]
        for alignment,current in (("slot",previous),("identity",[by_id[k] for k in order])):
            nominal=blocked=serial=extreme=start
            penalty=0.
            for i,(cheap,dear,parallel) in enumerate(zip(current,proposed,flags)):
                active=delta(cheap,dear,parallel)
                hold=delta(cheap,dear,False)
                nominal+=active
                serial+=hold
                jump=i<len(long_legs) and long_legs[i]
                if band:
                    extreme+=simultaneous(cheap,dear,*clocks,parallel and not jump)
                if jump:
                    penalty=max(penalty,active-hold)
                blocked+=hold if jump else active
            if band:
                key=alignment+"_extreme"
                if key not in best or extreme<best[key][0]:
                    best[key]=(extreme,seq)
            for label,val in (("full",nominal),("lost_one",nominal-penalty),("blocked",blocked),("serial",serial)):
                name=alignment+"_"+label
                if name not in best or val<best[name][0]:
                    best[name]=(val,seq)
        count+=1
    # Use no reliability bonus from reducing distance or reordering.
    retained=(1-outage)**len(order)
    fee=(1+len(order))*opt["compute_ms"]/1000.
    if band:
        # A common disruption forfeits any time saving. Give no bonus
        # to a worse plan when that happens. Union bound on the stressed
        # per-read rate, without assuming independent outages.
        retained=max(0.,1.-len(order)*max(outage,band["stress_outage"]))
    cases={k:(1. if band and v[0]<0 else retained)*v[0]-fee for k,v in best.items()}
    robust=min(("slot_blocked","identity_blocked"),key=cases.get)
    guarded=cases[robust]
    # A transferred edge is supported by other places, not the target.
    # Refuse to change the first instruction on speculative overlap alone.
    if transfers:
        robust=min(("slot_serial","identity_serial"),key=cases.get)
    gross=cases[robust]
    extra=opt.get("ordering_extra_risk",0.)
    if not isfinite(extra) or not 0<=extra<=1:
        return dict(why="invalid-risk")
    info={}
    if band:
        info.update(service_envelope=band,old_extreme_s=min((1-outage)**len(order)*best[x+"_extreme"][0]
                             for x in ("slot","identity"))-fee-extra*s.remaining)
    return dict(why="measured",gain_s=gross-extra*s.remaining,extra_risk=extra,**info,
          serial_s=min(cases[k+"_serial"] for k in ("slot","identity")),
          sensitivities=cases,pricing_rule=robust,unconfirmed_jumps=long_legs,
          transfers=transfers,conditional_gain_s=guarded-extra*s.remaining,
          planned=order,credit_checks=credits,suggested_first=suggested,
          approach_clock=quote,full_reserve_credits=worst,
          optimistic_reference=best[robust][1],trials=count,clock=clocks,
          raw_difference_s=best[robust][0],retained=retained,failed=failed,
          break_even_risk=max(0.,gross)/s.remaining,
          decision_extra_risk=max(0.,gross-opt["margin"])/s.remaining,
          exposure=photos,fee_s=fee,assumption=(
          ("Completed-read means in a historical width envelope. Equal interruption and movement risks. "
           if band else "Matched single-ID service by slot and by identity. Same service and physical risk. ")+
          "No overlap credit on unconfirmed non-adjacent flights. Historical interpolation, not a physical guarantee."))

def choose(s,suggested,goals,history,opt,mode):
    begin=perf_counter()
    order=available(s)
    answer=dict(suggested=suggested,selected=suggested,why="outside-scope",due=order)
    if len(order)>=3 and suggested in order:
        proposal=order[0]
        answer.update(why="aligned",nearest=proposal)
        if proposal!=suggested:
            proof=booking(s,order,opt)
            answer.update(why=proof["why"],proof=proof)
            if proof["ok"] and mode in ("without-history","prefetch"):
                answer.update(selected=proposal,why="first-local")
            elif proof["ok"] and mode=="flexed":
                if opt.get("three_service") and len(order)==3:
                    from .service_band import three
                    price=three(s,suggested,order,history,goals,opt)
                else:
                    price=estimate(s,suggested,order,history,goals,opt)
                answer.update(price=price,why=price["why"])
                if price["why"]=="measured":
                    if price["gain_s"]>opt["margin"]:
                        answer.update(selected=proposal,why="return-and-service")
                    else:
                        answer.update(why="preserve")
    answer["compute_s"]=perf_counter()-begin
    if answer["compute_s"]>opt["compute_ms"]/1000.:
        answer.update(selected=suggested,why="calculation-limit")
    return answer
