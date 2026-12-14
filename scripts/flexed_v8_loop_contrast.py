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


def replay(ep,cfg,h,variant,*,held_survey=None):
    method=("without-history" if variant in ("fixed-fewest","fixed-separate")
            else "flexed" if variant=="flexed" else ep.name)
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
    row=dict(setting=variant,supported=False)
    with TemporaryDirectory() as name,patch.object(Booking,"pending",during),patch.object(Booking,"answer",receipt):
        root=Path(name)
        flight=Rejoin(tape,root/"flight",None)
        robot=control.RowRobot(flight,dict(h,leg_span=opt["leg_span"]),settings,root)
        # Do not let compressed replay durations enter an estimate.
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
        journal=lines(root/"scheduler.jsonl")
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
            policy=method,choices=[(x["event"],x.get("step"),x.get("selected"),x.get("why"))
               for x in journal if x["event"] in ("survey-choice","released-order","remaining-order","detail-choice","transit-choice","common-route-choice")],
            postponed=[q["site"] for q in journal if q["event"]=="postponed"])
    return row


def study(ep,*,fixed=False):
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
    modes=("unchanged","fixed-separate","fixed-fewest") if fixed else MODES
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
    p.add_argument("--arm",choices=("flexed","early-group","without-history"),default="flexed")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    output=[study(BASE/k/a.arm,fixed=a.fixed_controls) for k in a.groups]
    write(a.out,dict(program=digest(Path(__file__)),groups=output,
           scope=("Exact nonclock request, answer, movement, early work, evidence and report only. "
                  "First divergence ends support. No alternate wall clock or new model outcome." if a.fixed_controls else
                  "Same nonclock dialogue, real services and moves. Original wall time plus lost overlap. "
                  "No online counterfactual or change to residual setup or overhead.")))
    for g in output:
        for v in g["rows"]:
            print(g["group"],v["setting"],v["calls"],v.get("fields"),v.get("reason"),v.get("extra_body_wait_s"))
