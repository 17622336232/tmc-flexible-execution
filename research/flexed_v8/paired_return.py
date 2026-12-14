"""V8 paired service-clock comparison for two already-released readings.

All numbers here are conditional forecasts. Route distances estimate
cost, never clearance. No observed motion time replaces the independent
bounded recovery check on either of the two orders.
"""
from collections import defaultdict
from dataclasses import replace
from math import isfinite
from statistics import mean

from . import leg_transfer,many_released,transit
from .inbound import hops
from .mobile import Costs,select
from .released_order import capacity,protect
from .return_join import protected_choice


def events(start,lower,upper,low_photo,high_photo,first_leg,undo,clocks,opt,*,failed_leg=None):
    """Charge complete pairs, including the camera, return and recovery.

    Lower and upper denote the two between-ID travel costs. Giving the
    original route FULL overlap remains favorable to that comparator.
    The alternative may overlap only its first supported hop with the
    outstanding reading. Compare by slot and by slot exchange. This legacy history lacks
    physical identities. The extra support check uses annotated rows.
    """
    fee=opt["compute_ms"]/1000.
    rows=defaultdict(list)
    seen=set()
    if not clocks or not all(isfinite(v) and v>0 for v in (
            lower,upper,low_photo,high_photo,first_leg,undo,fee)) or not isfinite(start) or (
            high_photo<low_photo or first_leg>upper):
        return dict(why="missing-clocks")
    # Loss of the first leg and its actual reverse, no shared service
    # credit. Same pair, no power to erase failures with a speed saving.
    loss=first_leg if failed_leg is None else failed_leg
    if not isfinite(loss) or loss<first_leg or not isfinite(start):
        return dict(why="invalid-leg")
    adverse=start-upper-high_photo-loss-undo
    bad=0
    for row in clocks:
        tag=row["layout"],row["block"],row["call"]
        times=row["times"]
        if (not tag[0] or tag in seen or not 1<=len(times)<=2 or
                any(not isfinite(t) or not 0<t<=opt["service_bound"] for t in times)):
            return dict(why="invalid-pair")
        seen.add(tag)
        if row["status"] in ("timeout","network_error"):
            vals=[0.]*5
            bad+=1
        elif row["status"]=="complete" and len(times)==2:
            a,b=times
            ref=max(0.,lower+low_photo-a)
            def gain(v):
                return start+ref-upper-high_photo+min(first_leg,max(0.,v-2*fee))
            # The two complete durations are common. Their sum cancels
            # for BOTH alignments, not the cost of their overlap.
            vals=[gain(a),gain(b),min(gain(a),gain(b)),gain(0.),min(gain(a),gain(b))-ref]
        else:
            return dict(why="unsupported-continuation")
        rows[tag[0]].append(vals)
    if len(rows)<max(4,opt["min_rows"]) or bad==len(clocks):
        return dict(why="insufficient-pairs",layouts=len(rows))
    grouped={k:[mean(col) for col in zip(*v)] for k,v in rows.items()}
    costs={}
    # Historical JSON key "identity" denotes the exchanged slot only.
    for j,name in enumerate(("slot","identity","both","no_overlap","free_reference")):
        # One whole failed movement after every layout deletion. Avoid
        # giving a repeated layout an artificial majority. Pay three
        # decision windows separately from the two measured read clocks.
        costs[name]=min(mean([v[j] for k,v in grouped.items() if k!=omit]+[adverse])
                       for omit in (None,*grouped))-3*fee
    return dict(why="measured",gain_s=costs["both"],sensitivities=costs,layouts=len(rows),
            pairs=len(clocks),interruptions=bad,extra_layout_s=adverse,grouped=grouped)


def price(state,first,alternative,history,goals,opt):
    """Require the exact next-actuator policy to support the priced hop."""
    fee=opt["compute_ms"]/1000.
    guard=opt["check_bound"]
    risk=opt.get("ordering_extra_risk",0.)
    if (not all(isfinite(x) for x in (risk,fee,guard)) or not 0<=risk<=1 or fee<=0 or guard<=0
            or not opt.get("split_transit") or not opt.get("renew_return_budget")
            or not opt.get("transfer_motion") or not opt.get("rejoin_on_reply")
            or not capacity(state,first,opt)["ok"] or not capacity(state,alternative,opt)["ok"]
            or first==alternative or len(state.order)!=6 or opt.get("disable_released_order")):
        return dict(why="not-eligible")
    if not history.get("two_released") or not history.get("read_pairs"):
        return dict(why="missing-clocks")
    matched=many_released.pricing(state,history,goals,opt)
    passage=leg_transfer.estimate(alternative,first,state.order,goals,history,opt)
    if (not matched or not passage or not passage["stress_s"] or len(passage["via"])!=3):
        return dict(why="unsupported-directed-transfer")
    via=passage["via"][1]
    edge,_,photos,_,_=matched
    routes=history["release_routes"][str(len(state.order))]
    endpoints=[(state.at,first),(state.at,alternative),(alternative,"H"),(first,"H")]
    transfer=[(alternative,via),(via,alternative),(via,first)]
    for k,(x,y) in enumerate(endpoints+transfer):
        obs=routes.get(x+">"+y,{})
        if obs.get("failed") or obs.get("groups",0)<(1 if k in (1,5) else 2):
            return dict(why="insufficient-directed-evidence",edge=[x,y])
    left,right,far,near=[edge(x,y) for x,y in endpoints]
    old,new=edge(first,alternative),edge(alternative,first)
    if (not all((left,right,far,near,old,new)) or not right[2] or not right[1] or not near[1]
            or new[2] or old[2] or not new[1]):
        return dict(why="incomparable-route")
    forward=routes[alternative+">"+via]
    reverse=routes[via+">"+alternative]
    last=routes[via+">"+first]
    transfer_high=max(new[1],passage["stress_s"],forward["max"]+last["max"]+2*guard)
    # A reversal can be dearer than either most recent directed observation.
    undo=max(reverse["max"],right[1] if via==state.at else 0.)+guard
    start=left[0]-right[1]-guard+far[0]-near[1]+photos[0]-photos[1]
    if (max(undo,forward["max"]+guard,right[1]+guard)>opt["move_bound"]
            or near[1]>opt["home_bound"] or photos[1]>opt["photo_bound"]):
        return dict(why="outside-envelope")
    # Prospective enrollment only. No actual balance or ledger is altered.
    m,p=opt["move_bound"],opt["photo_bound"]
    n=hops(state.at,alternative)
    next_state=replace(state,at=alternative,remaining=state.remaining-n*(m+guard)-p-2*guard,
                    sends=state.sends-1,motion_left=state.motion_left-n*m,age=fee,images=3)
    costs=Costs(goals,dict(history,leg_span=opt["leg_span"]))
    decision=select(next_state,costs,opt,"flexed")
    decision=protect(next_state,decision,3,opt)
    decision=protected_choice(next_state,decision,opt,3)
    chance=transit.select(next_state,first,via,costs,opt,"flexed",repairs=3)
    if (decision.get("target")!=first or decision["selected"]=="wait"
            or chance["selected"]!="transit"):
        return dict(why="unsupported-overlap",action=decision["why"],via=chance["why"])
    answer=events(start,old[0],transfer_high,*photos,forward["min"],undo,
                  history.get("read_pairs",()),opt,failed_leg=forward["max"]+guard)
    if answer["why"]=="measured":
        answer.update(extra_risk=risk,gain_s=answer["gain_s"]-risk*state.remaining,via=via,
               reference_floor=old[0],transfer_high=transfer_high,access_and_return=start,
               credited_leg=forward["min"],reverse=undo,fees=3*fee,
               assumptions="Matching two single-ID reads, static route class, admitted first hop, "
               "no differential error or outage. Recheck the actual departure separately.")
    return answer
