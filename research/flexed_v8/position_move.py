"""Optional one-leg, no-shutter prepositioning at the end of a real sweep."""
from dataclasses import replace
from math import isfinite
from time import perf_counter
from .conditional_choice import Prefix,reserve,candidates
from .dual_sensor import opposite
from .mobile import distance
from .position_choice import Coverage,Continuation,directions,scenarios,rank,transfer_stress


def reached(robot,s):
    from .required_transit import pose_ok
    poses=getattr(robot.flight,"visited",{})
    return (isinstance(s,str) and s.startswith("S") and s in poses and
            pose_ok(poses[s],robot.flight.goals.get(s)) and any(
            v.get("key")==s and v.get("epoch")==robot.epoch and v.get("sha256")
            and v.get("received") is not None for v in robot.flight.frames.values()))


def applicable(work,frame,known,signal,choice,opt,now):
    r=work.robot
    plan=work.plan
    s=work.bound_scope
    mark=getattr(signal,"written_at",None)
    return bool(opt.get("require_write") and opt.get("guarded_departure") and
       not opt.get("disable_forward") and frame.pending and frame.at==r.active()
       and work.valid() and s and s==r.timing_scope and s.parallel and
       s.applies(work.bound_task,r) and plan and plan.advance and not plan.named and plan.finish
       and not (work.saved or work.attached_group or work.historical or work.ready_here
                or work.question_order or plan.split_at or not work.group)
       and not choice.get("return_order") and not choice.get("physical_follow")
       and choice.get("selected") in ("W","P","P-defer")
       and choice.get("why") not in ("calculation-limit","no-certified-reference")
       and work.group==plan.next(known,work.delayed)
       and tuple(getattr(signal,"sites",()))==work.group
       and len(work.group) in (1,len(plan.order))
       and frame.at==work.group[-1] and known==work.book.facts
       and set(plan.order)-set(known)==set(work.group) and len(plan.order)>1
       and type(mark) in (float,int) and 0.<signal.sent_at<=mark<=now and isfinite(now)
       and all(reached(r,k) for k in plan.order))


def verify(robot,choice):
    site=choice["target"]
    return (choice.get("why")=="measured-survey-stop" and robot.active()==choice["at"]
            and site!=robot.active() and site!="H" and reached(robot,site)
            and robot.flight.visited.get(site)==choice["via_pose"]
            and robot.current_task() and robot.timing_scope and robot.timing_scope.parallel
            and robot.timing_scope==robot.original_measurement_scope
            and robot.ledger.permits(site) and robot.may_capture(site)
            and robot.single_leg(site))


def proof(paths,frame,r,opt,prefix,until):
    # Use the existing full-program certificate. It conservatively
    # reserves an extra shutter even though the proposed stop has none.
    stall=opt.get("stall_reserve_s")
    if (type(stall) not in (int,float) or not isfinite(stall) or stall<121.
            or frame.motion<=stall or frame.seconds<=stall):
        return dict(ok=False,reason="no-motion-reserve")
    room=replace(frame,seconds=frame.seconds-stall,motion=frame.motion-stall)
    ticket=reserve(paths,room,r.flight.goals,opt,prefix,until=until)
    if ticket["ok"]:
        for key in ("seconds","motion","recovery_motion"):
            ticket[key]+=stall
        ticket["stall_s"]=stall
    return ticket


def menu(work,frame,paths,opt,edges,limit):
    r=work.robot
    here=frame.at
    goals=r.flight.goals
    later=work.delayed
    routes=set(paths.values())
    out={}
    paths_delay=Prefix("W",(),later)
    normal=reserve(routes,frame,goals,opt,paths_delay,until=limit)
    if not normal["ok"]:
        return {}
    out["W"]=normal
    allowed=tuple(k for k in goals if k!="H" and r.may_capture(k))
    primary=opposite(here)
    for action in candidates(work.plan,work.group,work.book.facts,list(routes),allowed,
                             here,later,(),opt):
        if action.mode=="P" and action.visits==(primary,) and r.single_leg(primary):
            quoted=reserve(routes,frame,goals,opt,action,until=limit)
            if quoted["ok"]:
                out["P"]=quoted
    nearby=sorted((k for k in work.plan.order if k!=here and k in allowed),
                  key=lambda k:(distance(goals[k],goals[here]),k))
    for s in nearby[:2]:
        if (perf_counter()>=limit or (here,s) not in edges or not edges[here,s].direct
                or not reached(r,s) or not work.book.permits(s) or not r.single_leg(s)):
            continue
        ticket=proof(routes,frame,r,opt,Prefix("G",(s,),later),limit)
        if ticket["ok"]:
            out[s]=ticket
    return out


def common_support(agenda,table):
    """Check the union of all compatible paths before choosing a strategy."""
    supported={}
    missing={}
    for action,certificate in table.items():
        try:
            if action!="W":
                agenda.repair(action)
            for sequence in agenda.paths.values():
                for first,_,_ in agenda.suffixes(sequence)[0]:
                    agenda.contact(action,first,0.,True)
            supported[action]=certificate
        except LookupError as exc:
            missing[action]=str(exc)
    return supported,missing


def offer(work,frame,known,signal,incumbent,opt,until,now):
    """Revalidate at dispatch. This estimate has no command authority."""
    if not applicable(work,frame,known,signal,incumbent,opt,now):
        return incumbent
    mode=opt["position_method"]
    r=work.robot
    prior=r.costs.prior.get("position_panel")
    if not isinstance(prior,Coverage):
        return incumbent
    edges=prior.forecast(r.costs,opt["min_rows"])
    pos=dict(base=incumbent["selected"],at=frame.at,age=now-signal.written_at,
             proposed=[],state=[k for k in work.plan.order if k in known])
    def keep(why):
        return dict(incumbent,position=dict(pos,check=why))
    outcomes=directions(work)
    if not outcomes or perf_counter()>=until:
        return keep("incomplete-proof")
    table=menu(work,frame,outcomes,opt,edges,until)
    poses=tuple(k for k in table if k not in ("W","P"))
    pos.update(proposed=list(table),paths=len(outcomes),poses=list(poses))
    ref="P" if incumbent["selected"].startswith("P") else "W"
    if ref not in table or ref=="P" and incumbent.get("target")!=opposite(frame.at):
        return keep("different-ordinary-action")
    agenda=Continuation(work,edges,frame,opt,outcomes)
    supported,missing=common_support(agenda,table)
    pos.update(priced=list(supported),unpriced=missing)
    if ref not in supported or "W" not in supported:
        return keep("unsupported-base")
    poses=tuple(k for k in poses if k in supported)
    if len(supported)==1:
        return keep("no-bound-stop" if not missing else "unsupported-stop")
    if mode=="wait":
        best="W"
    elif mode=="prefetch":
        best="P" if "P" in supported else "W"
    elif mode in ("closest","farthest"):
        best=poses[0 if mode=="closest" else -1] if poses else ref
    elif mode in ("mean","adaptive","instrument","additional"):
        history,info=scenarios(work,opt,pos["age"])
        pos.update(blocks=info["blocks"],service_support=info["support"],basis=info.get("basis"))
        if not history:
            return keep("unpriced-camera")
        if mode in ("instrument","additional"):
            history,reason=transfer_stress(agenda,history,info,mode=="additional")
            pos.update(transfer=reason)
            if not history:
                return keep("unsupported-transfer")
            pos.update(stress_layouts=sum(k.startswith("unseen-") for k in history))
        try:
            decision=rank(agenda,supported,history,pos["age"],ref,until,generic=mode=="mean")
        except LookupError as e:
            return keep("missing-price-"+str(e))
        except TimeoutError:
            return keep("pricing-timeout")
        if decision is None:
            return keep("unsupported-or-timeout")
        pos.update(decision)
        best=decision["selected"]
    else:
        raise ValueError("Unregistered position strategy")
    if (perf_counter()>=until or not work.valid() or r.active()!=frame.at or
            work.book.facts!=known or not r.timing_scope.applies(work.bound_task,r)):
        return keep("changed-or-expired")
    pos.update(selected=best,check="evaluated")
    if best==ref and mode not in ("wait","prefetch"):
        return dict(incumbent,position=pos)
    if best=="W":
        return dict(incumbent,position=pos,selected="W",why="wait-for-destination",target=None,
                    visits=(),proof=table[best],delayed=work.delayed)
    base=dict(incumbent,position=pos,proof=table[best],delayed=work.delayed,return_order=())
    if best=="P":
        key=opposite(frame.at)
        return dict(base,selected=Prefix("P",(key,),work.delayed).label,why="measured-local-camera",
                    target=key,visits=(key,))
    return dict(base,selected="position",why="measured-survey-stop",target=best,visits=(best,),
                via_pose=dict(r.flight.visited[best]),via_target="pending-release")
