"""Turn off motion while a real, already sealed reply is pending.

No network or alternate images. Require identical non-clock requests and
identical final delivery before attaching any time sensitivity. A change in
trajectory, photo, action, grouping, budget or message is an unsupported cut.
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
from research.flexed_v8 import mobile_execution as control
from research.flexed_v8.sweep_runtime import Booking
from research.flexed_v8.referee import read,lines
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import distance
from research.flexed_v8.mobile_referee import close
from scripts.flexed_v8_rejoin_chain import OnPath,Recorded,Timeline
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data

MODES=("unchanged","hold-front","hold-number","hold-both","no-postponement")


class Rejoin(OnPath):
    def move(self,k,*,single=False,waypoint=None):
        super().move(k,single=single,waypoint=waypoint)
        if not k.startswith("D") or self.account.calls>=len(self.account.tape):
            return
        data=self.account.tape[self.account.calls]["input"]
        old=data["last_tool_feedback"]
        if set(old)=={"ok","position","yaw"} and data["geometry"]["station"]==k:
            pose=dict(old["position"],yaw=old["yaw"])
            if (not close(pose,self.goals[k]) or distance(pose,self.pose)>.005
                   or distance(pose,data["geometry"]["position"])>.005
                   or abs(pose["yaw"]-self.pose["yaw"])>.005):
                raise ValueError("Inconsistent final motion odometry")
            self.pose=pose


class ObservedPrices(control.RowRobot):
    """Expose only completed, bound clocks during an otherwise accelerated replay.

    The private record is an input to the replay engine. The live controller
    sees neither the next image nor the duration of an outstanding request.
    Eligibility and actual-slot checks still use the original controller code.
    """
    def bind(self,model):
        super().bind(model)
        original=model.request
        update=self.costs.update
        flight=self.flight
        prior_motion=flight.motion
        self.consumed=[]
        def price(a,b,seconds,photo=None):
            nonlocal prior_motion
            if not flight.step:
                raise ValueError("No completed action to price")
            event=flight.trace[flight.step-1]
            if photo is not None:
                if event["event"]!="camera_end" or a!=b or event["key"]!=b:
                    raise ValueError("Unmatched camera receipt")
                actual=read(model.check("private/flight/"+event["name"]+".json"))
                elapsed=actual["received"]-actual["camera_begin"]
                if (actual["key"]!=b or actual["epoch"]!=self.epoch or actual["received"]>event["t"]
                        or actual["sha256"]!=event["sha256"] or not elapsed>0):
                    raise ValueError("Wrong original shutter clock")
                update(a,b,0.,photo=elapsed)
            elif a!=b and b!="H":
                if (event["event"]!="move_end" or event["key"] not in (b,"via-"+b)
                        or not flight.motion>prior_motion):
                    raise ValueError("Unmatched movement receipt")
                update(a,b,flight.motion-prior_motion)
                prior_motion=flight.motion
        def observed(instructions,data,images,*args,**kw):
            old=self.ledger.facts
            result=original(instructions,data,images,*args,**kw)
            # Only after the normal request has checked prompt, attachments
            # and dialogue and the ledger has accepted the real evidence.
            n=model.calls
            key=data["geometry"]["station"]
            if (key not in old and key in self.ledger.facts and
                    not any(data.get(k) for k in ("pending_surveys","pending_details","pending_recheck"))):
                q=model.tape[n-1]
                record,=[v for v in lines(model.check("private/robot/scheduler.jsonl"))
                           if v["event"]=="receipt" and v["call"]==n]
                d=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]
                if (record["accepted"]!=[key] or record.get("feedback_s") is None or
                        not q["return_monotonic_seconds"]<=record["t"] or not d>0 or
                        abs(record["feedback_s"]-d)>1.e-7 or
                        self.ledger.rows[key]["evidence_image_id"]!=data["current_image_id"]):
                    raise ValueError("Different service at a released observation")
                self.costs.feedback.append((key,d))
                self.consumed.append(n)
            return result
        self.costs.update=price
        model.request=observed


def held_order_boundary(proposal,journal,request,body):
    """Post-hoc timing cut for a new check that retained an old command.

    Pre-feature logs have no dedicated reservation event. Only a matching
    current receipt, idle body and actually executed next movement support a
    clock. This cut never creates a substitute reply for a changed order.
    """
    i=proposal["step"]
    q=request[i-1]
    src=q["input"]["current_image_id"]
    action=(q.get("output") or {}).get("action") or {}
    at=q["input"]["geometry"]["station"]
    selected=proposal["selected"]
    if (proposal["event"]!="remaining-order" or proposal["suggested"]!=selected
            or proposal["source"]!=src or proposal["at"]!=at
            or not at.startswith("D") or action.get("type")!="move" or action.get("goal")!=selected
            or action.get("immediate",False) is not False):
        return []
    events=[r for r in journal if r["event"]=="receipt" and r.get("call")==i]
    if len(events)!=1:
        return []
    item=events[0]
    t=item["t"]
    if (not q["return_monotonic_seconds"]<=t or at not in item["accepted"]
            or set(proposal["due"])!=set(item["remaining"]) or item["conflict"] or item["violations"]
            or any(u>q["dispatched_monotonic_seconds"] and l<t for l,u,_,_ in body)):
        return []
    moves=[r for r in body if r[0]>=t]
    actual=next((v for v in moves if not (v[2]=="move" and v[3].startswith("via-"))),None)
    if (not actual or actual[2:]!=("move",selected) or i>=len(request)
            or actual[1]>request[i]["dispatched_monotonic_seconds"]):
        return []
    return [dict(t=moves[0][0],post_receipt=True)]


def await_confirmation(loop,task,choice,data,prior,at,site,signal):
    """Post-seal timing intervention on an already selected ordinary visit.

    Wait for the actual response. Proceed only if the normal model explicitly
    orders exactly that destination. Keep the same after-camera sensor read.
    Never manufacture a grant, an image, a replacement answer or a decision.
    """
    robot=loop.robot
    book=robot.ledger
    proof=choice.get("proof") or {}
    old=book.facts
    if (not at.startswith("S") or not proof.get("ok") or choice.get("inserted")
            or choice.get("target")!=site or choice.get("selected")=="wait"
            or not signal.is_set() or task.done() or at in old or site in old
            or at!=robot.active() or not robot.fresh() or not book.permits(site)
            or not book.offer or book.offer!=prior.order or not prior.on_owed
            or book.conflict or book.violations or loop.held
            or data.get("pending_surveys") or data.get("pending_recheck")):
        raise ValueError("No pre-authorized single departure")
    reply=task.result()
    current=book.facts
    action=reply.get("action") or {}
    if (action.get("type")!="move" or action.get("goal")!=site or reply.get("report")
            or action.get("immediate",False) is not False or set(action)-{"type","goal","immediate"}
            or at!=robot.active() or not robot.fresh() or not book.permits(site)
            or not robot.single_leg(site) or book.offer!=prior.order or book.offer!=robot.intent.order
            or not robot.intent.on_owed or book.conflict or book.violations
            or set(current)!=(set(old)|{at}) or any(current[k]!=v for k,v in old.items())
            or book.rows[at]["evidence_image_id"]!=data["current_image_id"]
            or site not in {x.name for x in book.outstanding}
            or proof["seconds"]>=robot.execution_deadline_monotonic-monotonic()
            or proof["motion"]>=robot.motion_limit-robot.flight.motion
            or proof["sends"]>loop.model.request_budget.limit-loop.model.calls):
        raise ValueError("The response changed the requested visit or permission")
    robot.log("confirmed-after-reply",step=loop.step,site=site,origin=at)
    robot.move(site,single=True)
    loop.held=robot.observe()
    return choice


def replay(ep,cfg,h,variant,*,held_survey=None):
    method=("without-history" if variant in ("fixed-fewest","fixed-separate")
            else "prefetch" if variant=="prefetch" else "flexed" if variant=="flexed" else ep.name)
    hold_d=variant in ("hold-both","hold-number")
    hold_s=held_survey is not None or variant in ("hold-both","hold-front")
    class Conditional(Recorded):
        def request(self,prompt,data,images):
            if hold_d and data["geometry"]["station"].startswith("D"):
                # Preserve the real input, only suppress a dispatch callback.
                # The actuator sees the answer before it can leave this pose.
                self.dispatch_signal=None
            return super().request(prompt,data,images)
    tape=Conditional(ep,cfg)
    opt=dict(cfg["policy"])
    if ep.name=="early-group" and method=="early-group":
        method="without-history"
        opt["earliest_group"]=True
    if variant=="fixed-separate":
        opt["fixed_separate"]=True
    if hold_s:
        opt["packet_stage"]=False
    keep_schedule=bool(opt.get("resume_paused_sweep") and opt.get("strict_sweep_receipt"))
    if variant=="no-postponement" and keep_schedule:
        opt["disable_sweep_deferral"]=True
    settings=dict(policy=opt,motion_budget=cfg["motion_budget"])
    pending=Booking.pending
    answer=Booking.answer
    def during(job,loop,future,event,facts):
        if not hold_s:
            # The replay renderer is instantaneous. Signal a completed
            # service once the just-consumed physical time crosses its
            # original return, without revealing the future time to policy.
            old=tape.tape[tape.calls-1]
            class Boundary:
                def done(self):
                    return (future.done() or (flight.step>0 and
                       flight.trace[flight.step-1]["t"]>=old["return_monotonic_seconds"]))
            return pending(job,loop,Boundary(),event,facts)
        # Still pay the backup exposure, and retain all three reminders,
        # grants and all-or-nothing packet and tail reservations.
        with patch.object(loop.robot,"single_leg",return_value=False):
            return pending(job,loop,future,event,facts)
    def receipt(job,loop,reply,before,goal):
        if held_survey is not None:
            held_survey(loop,goal)
        if (not keep_schedule and variant=="no-postponement" and goal and goal.startswith("D") and job.following()
                and loop.ledger.permits(goal) and goal not in loop.ledger.facts and job.staged):
            job.abandon(loop,"no-postponement")
            return None
        return answer(job,loop,reply,before,goal)
    from research.flexed_v8 import departure
    actual=departure.advance
    def single(loop,task,choice,data,prior,at,site,signal):
        # A lone first item of a multi-item plan can have the same payload
        # as a singleton. Suppress the action here, never the plan's signal.
        if hold_s and at.startswith("S"):
            return None
        return actual(loop,task,choice,data,prior,at,site,signal)
    row=dict(setting=variant,supported=False)
    with TemporaryDirectory() as name,patch.object(Booking,"pending",during),patch.object(
            Booking,"answer",receipt),patch.object(departure,"advance",single):
        root=Path(name)
        flight=Rejoin(tape,root/"flight",None)
        use_observed=bool(opt.get("adjust_live_services") and opt.get("dispatch_clock"))
        robot=(ObservedPrices if use_observed else control.RowRobot)(
                       flight,dict(h,leg_span=opt["leg_span"]),settings,root)
        if not use_observed:
            # Preserve legacy controls. Never use the accelerated local durations.
            robot.costs.update=lambda *args,**kw:None
        try:
            report,stats=control.run(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
                   model=tape,trace=Timeline(root/"timeline.jsonl"),method=method,settings=settings,started=monotonic())
            if (report!=read(tape.check("result.json"))["report"] or tape.calls!=len(tape.tape)
                    or stats["calls"]!=tape.calls or flight.active!="H" or robot.ledger.outstanding
                    or flight.step!=len(flight.trace) or not robot.ledger.permits("H")
                    or robot.ledger.violations or robot.ledger.conflict):
                raise ValueError("Different full delivery")
            for v in report["records"]:
                name=v["evidence_image_id"]
                if digest(root/(name+".jpg"))!=digest(tape.check("private/robot/"+name+".jpg")):
                    raise ValueError("Evidence was replaced")
            row.update(supported=True,fields=len(report["records"]))
        except (ValueError,RuntimeError) as e:
            row.update(reason=str(e)[:160])
        if use_observed:
            row.update(feedback_calls=robot.consumed)
        journal=lines(root/"scheduler.jsonl")
        if opt.get("resume_deferred_leg"):
            row.update(deferred_legs=[v for v in journal if v["event"].startswith("deferred-leg-")])
        active=[(x["step"],x.get("site") or x.get("via")) for x in journal
               if x["event"] in ("advance","advance-followup","transit-start","packet-stage-start","id-leg-start","common-route-start")]
        # Retain compact payment checks at the actual stage boundary.
        log=lines(tape.check("private/robot/scheduler.jsonl"))
        reserves=[]
        for x in journal:
            if x["event"] not in ("sweep-renew","selection","transit-choice","released-order","remaining-order",
                                   "detail-choice","survey-choice","id-leg-choice","common-route-choice") or not (x.get("proof") or {}).get("ok"):
                continue
            live=[v for v in log if (v["event"],v.get("step"))==(x["event"],x.get("step"))]
            if not live and x["event"]=="remaining-order" and row["supported"]:
                live=held_order_boundary(x,log,tape.tape,clock_data(ep)[1])
            if len(live)!=1:
                if row["supported"]:
                    row.update(supported=False,reason="No matching reservation")
                continue
            proof=x["proof"]
            t=live[0]["t"]
            used=sum(z-a for a,z,kind,_ in clock_data(ep)[1] if kind=="move" and z<t)
            at=sum(v["dispatched_monotonic_seconds"]<=t for v in tape.tape)
            # For a suppressed early sweep, account from the original
            # boundary with all earlier motion charged. This overstates used motion.
            reserves.append(dict(event=x["event"],step=x["step"],t=t,post_receipt=live[0].get("post_receipt",False),
                slack_s=flight.flight[0]["until"]-t-proof["seconds"],
                available_sends=cfg["per_arm"]-at-proof["sends"],
                available_motion=cfg["motion_budget"]-used-proof["motion"]))
        row.update(calls=tape.calls,path=flight.route,heard=tape.reached,advances=active,balances=reserves,
            waited=[(x["step"],x["site"]) for x in journal if x["event"]=="confirmed-after-reply"],
            policy=method,choices=[(x["event"],x.get("step"),x.get("selected"),x.get("why"))
               for x in journal if x["event"] in ("survey-choice","released-order","remaining-order","detail-choice","transit-choice","common-route-choice")],
            postponed=[q["site"] for q in journal if q["event"]=="postponed"])
    return row


def release_threshold(agreement,jobs,body):
    """Optimistic time available for one final joint reply on the same legs.

    Post-seal only. Even allow zero backup exposures and no setup costs.
    The actual ID station must depend on a front in the final packet.
    """
    steps=agreement["actions"]
    if (not agreement.get("supported") or len(steps)!=4 or len(jobs)!=6
            or [x["step"] for x in steps]!=[2,3,4,5]
            or [x["origin"] for x in steps]!=["S1","S2","S3","S4"]
            or [x["target"] for x in steps[:3]]!=["S2","S3","S4"]
            or steps[-1]["target"] not in ("D2","D3")):
        raise ValueError("Not a matched pending-release four-front sequence")
    sent=jobs[1][0]
    last=steps[-1]
    arrival=last["move"]
    parent=int(last["target"][1:])
    release=jobs[parent][1]
    service=jobs[4]
    if not (sent<release<service[0]<=arrival<service[1]):
        raise ValueError("No earlier confirmed conditional departure")
    path=[x for x in body if x[0]>=sent and x[0]<arrival]
    if ([(k,s) for _,_,k,s in path]!=[(k,s) for s in ("S2","S3","S4") for k in ("move","photo")]
            or any(not sent<=a<b<=arrival for a,b,*_ in path)
            or any(a[1]>b[0] for a,b in zip(path,path[1:]))):
        raise ValueError("Different intermediate body sequence")
    travel=sum(b-a for a,b,*_ in path)
    earliest=max(jobs[1][1],sent+travel)
    return dict(elapsed_until_move=arrival-sent,first_service_s=jobs[1][1]-sent,
                must_capture_s=travel,threshold_s=arrival-earliest,first_allowed=release,
                assumed="Measured actions and first query. No setup or spares. Same order and positive. "
                        "No extra approach, alternate routes, partial grants or answer prediction.")


def agreement(ep,cfg,h):
    """Keep all non-clock inputs identical. Only ordinary confirmed steps.

    Compare command/action order in the full controller and charge actual
    body intersections plus the recorded gap from landing to shutter. The
    tiny gap is reported separately. No later booking may exceed a limit.
    """
    observed=audit(ep,cfg)
    if not observed["passed"]:
        return dict(supported=False,reason="Not a completed arm")
    first=replay(ep,cfg,h,"unchanged")
    if not first["supported"]:
        return dict(supported=False,baseline=first,reason="Cannot reproduce initial task")
    from research.flexed_v8 import departure
    with patch.object(departure,"advance",await_confirmation):
        later=replay(ep,cfg,h,"wait-confirmed")
    log=lines(ep/"private/robot/scheduler.jsonl")
    moves=[(e["step"],e["site"]) for e in log if e["event"]=="advance"]
    expected=[(e["step"],e["site"]) for e in log if e["event"]=="same-destination"]
    if (not later["supported"] or not moves or moves!=expected or first["advances"]!=moves
            or later["advances"] or later["waited"]!=moves
            or any(first[k]!=later[k] for k in ("calls","heard","path","postponed","fields","choices"))):
        return dict(supported=False,reason="Not the same confirmed visits",baseline=first,after=later)
    jobs,body,open_action=clock_data(ep)
    if open_action:
        raise ValueError("Open physical action")
    effect=[]
    for i,target in moves:
        a,b,_,_=jobs[i-1]
        bound=jobs[i][0]
        recorded,=[e for e in log if e["event"]=="advance" and e["step"]==i]
        if not a<=recorded["t"]<b:
            raise ValueError("The departure was not scheduled during the service")
        receipts=[v for v in log if v["event"]=="receipt" and v["call"]==i]
        if len(receipts)!=1 or not b<=receipts[0]["t"]<=bound:
            raise ValueError("Missing answer boundary")
        actions=[v for v in body if a<=v[0]<bound]
        if not (len(actions)==2 and actions[0][2:]==("move",target)
                and actions[1][2:]==("photo",target)):
            raise ValueError("Expected one direct movement and exposure")
        (l,r,_,_),(p,s,_,_)=actions
        if not recorded["t"]<=l<b or not l<r<=p<s<=bound:
            raise ValueError("Departure-approval time mismatch")
        overlap=min(r,b)-l+max(0.,min(b,s)-p)
        effect.append(dict(step=i,target=target,origin=recorded["origin"],sent=a,ready=b,
             move=l,arrival=r,shutter=p,exposed=s,overlap_s=overlap,charge_s=min(b,s)-l,
             blocked_if_held_s=b-l))
    used=sum(r["overlap_s"] for r in effect)
    cost=sum(r["charge_s"] for r in effect)
    paid=0
    balances=[]
    for proof in later["balances"]:
        penalty=sum(v["charge_s"] for v in effect if v["step"]<proof["step"])
        if proof["event"]=="selection":
            own=[v for v in effect if v["step"]==proof["step"]]
            if own:
                penalty+=own[0]["ready"]-proof["t"]
                paid+=1
        slack=proof["slack_s"]-penalty-cfg["policy"]["compute_ms"]/1000.
        balances.append(dict(proof,after_s=slack))
    if (paid!=len(moves) or abs(used-observed["overlap_s"])>1.e-5
        or observed["elapsed_s"]+cost>=cfg["deadline"] or
        any(t["available_sends"]<0 or t["available_motion"]<=0 or t["after_s"]<=0 for t in balances)):
        raise ValueError("An overlap or resource bound is not accounted for")
    return dict(supported=True,group=ep.parent.name,arm=ep.name,seal=digest(ep/"digests.json"),
        baseline=first,after=later,balances=balances,actions=effect,body_overlap_s=used,
        camera_gap_s=cost-used,elapsed_s=observed["elapsed_s"],held_s=observed["elapsed_s"]+cost,
        limit="Signed nonclock dialogue, frozen odometry, actions, response and residual setup durations. "
              "Only when every nominated move is confirmed by the actual answer. Not a new run.")


def study(ep,*,fixed=False,confirmed=False):
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    history=Path(cfg["history"])
    if (digest(history)!=reg["files"][str(history)] or ep.name not in ("flexed","early-group","without-history")
            or not cfg["policy"].get("flexible_width")):
        raise ValueError("Wrong trial type")
    original=audit(ep,cfg)
    if not original["passed"]:
        return dict(group=ep.parent.name,completed=False,failure=original["errors"],rows=[])
    h=read(history)
    if any(str(ep.parent)+"/" in k for k in h["sources"]):
        raise ValueError("Mixed observation times")
    if confirmed:
        if fixed:
            raise ValueError("Different comparisons")
        out=agreement(ep,cfg,h)
        if out["supported"] and cfg["count"]==4:
            try:
                bound=release_threshold(out,*clock_data(ep)[:2])
            except ValueError as err:
                out.update(conditional_unavailable=str(err))
            else:
                terminals=[v["duration"] for v in h["terminal_triples"] if v["ok"] and v["terminal"]]
                bound.update(earlier_six_count=len(terminals),earlier_six_min_s=min(terminals,default=None))
                out.update(conditional=bound)
        return out
    modes=("unchanged","fixed-separate","fixed-fewest","prefetch") if fixed else MODES
    results=[replay(ep,cfg,h,v) for v in modes]
    q,body,_=clock_data(ep)
    questions=lines(ep/"private/robot/model_calls.jsonl")
    # A disabled movement does not suppress the already paid, same-site
    # backup before it. Count only what ran after physical departure.
    delays={"S":0.,"D":0.}
    placements=[]
    for a,b,_,n in q:
        station=questions[n-1]["input"]["geometry"]["station"]
        flight=next((l for l,u,kind,k in body if kind=="move" and a<=l<b),None)
        if flight is None:
            continue
        amount=sum(max(0.,min(b,u)-max(flight,l)) for l,u,kind,k in body if l>=flight and l<b)
        delays[station[0]]+=amount
        placements.append(dict(step=n,at=station,seconds=amount))
    expected=[(x["step"],x.get("site") or x.get("via")) for x in lines(ep/"private/robot/scheduler.jsonl")
              if x["event"] in ("advance","advance-followup","transit-start","packet-stage-start","id-leg-start","common-route-start")]
    for v in results:
        filt={"hold-both":("S","D"),"hold-front":("S",),"hold-number":("D",)}.get(v["setting"],())
        match=[(i,k) for i,k in expected if questions[i-1]["input"]["geometry"]["station"][:1] not in filt]
        if v["supported"] and v["advances"]!=match:
            v.update(supported=False,reason="Different carried work")
        if not results[0]["supported"] and v["supported"]:
            v.update(supported=False,reason="Reference trajectory is unsupported")
        if not v["supported"]:
            continue
        cost=0.
        if v["setting"] in ("hold-front","hold-both"):
            cost+=delays["S"]
        if v["setting"] in ("hold-number","hold-both"):
            cost+=delays["D"]
        # Check every balance even with all the added delay charged
        # before every later reservation, never against compressed wall time.
        for proof in v["balances"]:
            earlier=sum(r["seconds"] for r in placements if r["at"][:1] in filt and
                     q[r["step"]-1][0]<=proof["t"])
            proof["after_s"]=proof["slack_s"]-earlier-cfg["policy"]["compute_ms"]/1000.
        if any(p["after_s"]<=0 or p["available_sends"]<0 or p["available_motion"]<=0 for p in v["balances"]):
            v.update(supported=False,reason="Insufficient actual budget")
            continue
        if fixed:
            # No elapsed time claim for a new controller on a saved tape.
            if (not v["balances"] or any(v[k]!=results[0][k] for k in
                    ("fields","calls","path","heard","advances","postponed"))):
                v.update(supported=False,reason="Unmatched schedule or no observed reserve")
            else:
                v.update(same_execution=True)
        else:
            v.update(extra_body_wait_s=cost,estimate_same_answers_s=original["elapsed_s"]+cost)
    # Independent partition of every measured body/service intersection.
    # Preserve the on-site shutter, then charge movement and later shutters.
    stay=flight=other=0.
    for a,b,_,i in q:
        left=False
        for l,u,kind,k in body:
            if u<=a or l>=b:
                continue
            dt=min(u,b)-max(l,a)
            if kind=="move":
                left=True
                flight+=dt
            elif left:
                other+=dt
            else:
                stay+=dt
    expected=flight+other
    if (abs(stay+expected-original["overlap_s"])>1.e-5 or
            abs(expected-sum(delays.values()))>1.e-5):
        raise ValueError("A body interval was dropped or counted twice")
    losses={v["setting"]:v["extra_body_wait_s"] for v in results if "extra_body_wait_s" in v}
    if "hold-both" in losses:
        if abs(expected-losses["hold-both"])>1.e-5:
            raise ValueError("Different overlap charge")
        if ({"hold-front","hold-number"}<=set(losses) and
                abs(expected-losses["hold-front"]-losses["hold-number"])>1.e-5):
            raise ValueError("Inconsistent partial ablations")
    return dict(group=ep.parent.name,arm=ep.name,completed=True,rows=results,booked=placements,
                partition=dict(stationary=stay,moving=flight,after_departure=other),
                original_s=original["elapsed_s"],seal=digest(ep/"digests.json"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("groups",nargs="+")
    p.add_argument("--fixed-controls",action="store_true")
    p.add_argument("--confirm-first",action="store_true")
    p.add_argument("--arm",choices=("flexed","early-group","without-history"),default="flexed")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.confirm_first:
        if a.fixed_controls:
            p.error("Choose one intervention")
        output=[study(BASE/k/a.arm,confirmed=True) for k in a.groups]
        write(a.out,dict(program=digest(Path(__file__)),groups=output))
        for name,g in zip(a.groups,output):
            print(name,g.get("supported"),g.get("reason"),g.get("body_overlap_s"),g.get("held_s"))
        raise SystemExit
    output=[study(BASE/k/a.arm,fixed=a.fixed_controls) for k in a.groups]
    write(a.out,dict(program=digest(Path(__file__)),groups=output,
           scope=("Exact nonclock request, answer, movement, early work, evidence and report only. "
                  "First divergence ends support. No alternate wall clock or new model outcome." if a.fixed_controls else
                  "Same nonclock dialogue, real services and moves. Original wall time plus lost overlap. "
                  "No online counterfactual or change to residual setup or overhead.")))
    for g in output:
        for v in g["rows"]:
            print(g["group"],v["setting"],v["calls"],v.get("fields"),v.get("reason"),v.get("extra_body_wait_s"))
