"""Retain an unsubmitted front prefix across a priority close-up.

The pause does not authorize a new action. Resume only if the *next*
ordinary close-up turn returns the requested ID and independently sends
the robot back to the first unfinished front. No earlier exposure can
replace the current one or grant a conditional reading.
"""
from hashlib import sha256
from time import monotonic,perf_counter

from .arrival import matches
from .frontier_batches import catalogue
from .mobile import State,shell
from .intent import local_grant
from .sweep_runtime import VariableBooking,stable

NOTICE="""
优先近拍后，如果你仍要求到下一组待查正面起点继续，工具须真实到达。该组已实拍未判读且仍有效的历史正面可以继续使用。
请求中以 capture_ros 表示实际拍摄时间，历史图可能稍后才登记。末图仍须在本组末台新拍。要求重新拍摄时明确选择 observe。
"""


def pause(job,loop,reply,before,goal):
    """Save pictures off the outgoing message. Never divert an urgent action."""
    r=loop.robot
    action=reply.get("action") or {}
    later=tuple(job.following())
    step=loop.step
    start=perf_counter()
    if (not job.variable or job.i+2!=len(job.groups) or not 2<=len(later)<=3
            or not before.on_owed or r.intent!=before or not job.valid(loop)
            or not loop.options.get("strict_sweep_receipt") or not loop.options.get("resume_paused_sweep")
            or not isinstance(goal,str) or not goal.startswith("D") or goal in loop.ledger.facts
            or not loop.ledger.permits(goal) or job.lost or not loop.options.get("resume_width")
            or action.get("type")!="move" or r.resolve(action.get("goal"))!=goal or reply.get("report")
            or getattr(loop,"paused",None) or any(k in r.ledger.facts for k in later)
            or tuple(k for k in before.order if k not in r.ledger.facts)!=later
            or tuple(a[0]["key"] for a in job.staged)!=later[:len(job.staged)]):
        return False
    prior=r.ledger.rows[shell(goal)]["evidence_image_id"]
    prefixes=tuple(job.staged[:len(later)-1])
    saved={p["key"]:job.backup[p["key"]] for p,g in prefixes if p["key"] in job.backup}
    loop.paused=dict(turn=step,site=goal,later=later,epoch=r.epoch,grant=before,source=prior,
                     items=prefixes,backup=saved,known=r.ledger.facts,opened=job.opened,
                     timestamp=monotonic())
    r.log("sweep-pause",step=step,site=goal,source=prior,group=later,
          urgent=action.get("immediate") is True,carried=[p["exposure"] for p,g in prefixes],
          reserved={k:q[0]["exposure"] for k,q in saved.items()},
          unused=[p["exposure"] for p,g in job.staged[len(prefixes):]],compute_s=perf_counter()-start)
    loop.sweep=None
    return True


def authentic(r,item,k,cut):
    f,g=item
    raw=r.flight.frames.get(f["exposure"])
    return bool(raw and raw["key"]==k==f["key"] and f["epoch"]==raw["epoch"]==cut["epoch"]==r.epoch
        and f["received"]==raw["received"] and f["camera_begin"]==raw["camera_begin"]
        and cut["opened"]<=f["camera_begin"]<=f["received"]<cut["timestamp"]
        and f["ros_stamp"]==raw["ros_stamp"]>f["after"] and matches(f,r.flight.goals[k])
        and matches(g,r.flight.goals[k]) and g["station"]==k and raw["sha256"]==f["sha256"]
        and sha256(f["data"]).hexdigest()==raw["sha256"])


def restart(loop):
    """Make a new worst-case booking before drawing on a saved prefix."""
    cut=loop.paused
    step=loop.step+1
    if not cut or step<=cut["turn"]+1:
        return
    loop.paused=None
    start=perf_counter()
    r=loop.robot
    opt=loop.options
    ledger=loop.ledger
    d=cut["site"]
    group=cut["later"]
    k=group[0]
    prev=r.last_return
    def stop(reason):
        r.log("sweep-rejoin-denied",step=step,reason=reason,turn=cut["turn"],compute_s=perf_counter()-start)
    if (step!=cut["turn"]+2 or not prev or prev["step"]!=step-1 or prev["at"]!=d
            or prev["type"]!="move" or prev["to"]!=k or prev["stop"] or not loop.combine
            or r.active()!=k or r.intent!=cut["grant"] or r.epoch!=cut["epoch"]
            or not stable(loop,cut["grant"].order) or not matches(r.snapshot(),r.flight.goals[k])
            or d not in ledger.facts or ledger.rows[d]["evidence_image_id"]!=prev["id"]
            or ledger.rows[shell(d)]["evidence_image_id"]!=cut["source"]
            or ledger.facts!={**cut["known"],d:ledger.facts[d]}
            or loop.releases or loop.held or loop.sweep or loop.front_repairs or loop.repair_front
            or loop.ids.debt or loop.ids.active or loop.ask_held or loop.retained or loop.survey_tail
            or loop.protected or loop.standby or loop.arrival_pair or loop.recovery_due
            or loop.packet_repairs or loop.repair_at or loop.single_arrival or loop.pair):
        return stop("different-continuation")
    carry=cut["items"]
    previous=0.
    for target,item in zip(group,carry):
        if not authentic(r,item,target,cut) or item[0]["camera_begin"]<=previous:
            return stop("invalid-prefix")
        previous=item[0]["received"]
        backup=cut["backup"].get(target)
        if backup:
            if not authentic(r,backup,target,cut) or backup[0]["camera_begin"]<=previous:
                return stop("invalid-backup")
            previous=backup[0]["received"]
        elif target!=k:
            # A missing second spare can only be made at that actual
            # station. Do not turn the stored photo into a reserve.
            return stop("missing-prefix-backup")
    def state():
        return State(ledger.offer,ledger.facts,k,0.,r.execution_deadline_monotonic-monotonic(),
                loop.model.request_budget.limit-loop.model.calls,3,r.motion_limit-r.flight.motion,
                verified_finish=r.intent.on_finish,
                local_detail=local_grant(opt,r.intent),
                collective_tails=ledger.continuations() if getattr(ledger,"collective",False) else ())
    s=state()
    if opt.get("reprice_paused"):
        from .frontier_batches import resumed
        choices=resumed(s,opt,group,len(carry),cut["backup"])
    else:
        choices=[p for p in catalogue(s,opt) if p["ok"] and p["packets"]==[list(group)]]
    if (len(choices)!=1 or not r.single_leg(group[max(1,len(carry))])
            or not stable(loop,s.order)):
        return stop("not-certified")
    proof=choices[0]
    now=state()
    dt=perf_counter()-start
    if (now.motion_left<=proof["motion"] or now.sends<proof["sends"] or now.remaining<=proof["seconds"]
            or r.intent!=cut["grant"] or now.facts!=s.facts or dt>opt["compute_ms"]/1000.):
        return stop("late-reservation")
    r.log("sweep-rejoin",step=step,turn=cut["turn"],site=d,detail=prev["id"],source=cut["source"],
          remaining=now.remaining,motion=now.motion_left,slots=now.sends,group=group,
          carried=[p["exposure"] for p,g in carry])
    # A newly acquired first frame is needed when none was retained.
    # Keep the original image clocks in both the archive and prompt.
    loop.held=carry[0] if carry else r.observe()
    r.log("survey-choice",step=step,first=loop.held[0]["exposure"],method=loop.method,
          pending=now.work(),selected="combine",proof=proof,why="resume-released-group",
          compute_s=dt,target=group[1])
    job=VariableBooking(loop,now,proof)
    loop.sweep=job
    if carry:
        job.staged=list(carry)
        job.backup.update(cut["backup"])
    job.prepare(loop)
    if loop.sweep:
        job.queued=dict(facts=ledger.facts,intent=r.intent,calls=loop.model.calls)
