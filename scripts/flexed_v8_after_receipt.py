"""Delay direct departures, shared waypoint legs or both until reply.

The comparison keeps earned backup exposures, task understanding, grants,
physical trajectory and ordinary successful feedback. It is a conditional
sensitivity on a static, sealed trace. No request, movement or score is
created for a different observation stream.
"""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8 import departure,shared_transit
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_loop_contrast import replay
from scripts.flexed_v8_prefix_clock import branch,elapsed_prefix
from scripts.flexed_v8_mobile_analysis import BASE,clock_data,audit
from scripts.flexed_v8_mobile_integrity import timing_and_adoption
from scripts.flexed_v8_diagnostics import write


def delay_leg(start,camera_end,receipt):
    if not start<camera_end or not start<receipt:
        raise ValueError("No physical action over an outstanding request")
    # Compare max(receipt, camera_end) with receipt + (camera_end-start).
    return min(camera_end,receipt)-start


def front_delay(origin,issued,returned,steps,body):
    """Time owed at a returned survey, excluding the original spare photo.

    Conservative support: a continuous ordered front sweep, no interruption,
    with the last recorded move still in flight at the receipt. Only evidence
    up to the receipt is charged. Later camera deliveries are checked outside
    the controller, against the original sealed run.
    """
    if (not steps or not origin.startswith("S") or not issued<returned
            or len(set(steps))!=len(steps) or origin in steps
            or any(not k.startswith("S") for k in steps)):
        raise ValueError("Unmatched front flight")
    position=origin
    first=None
    moves=[]
    end=issued
    occupied=0.
    for a,b,kind,site in body:
        if b<=issued or a>=returned:
            continue
        last_kind=kind
        if not end<=a<b:
            raise ValueError("Unaccounted flight at dispatch")
        if kind=="move":
            moves.append(site)
            position=site
            if first is None:
                first=a
        elif kind!="photo" or site!=position:
            raise ValueError("Photo off the recorded flight")
        if first is not None:
            occupied+=min(b,returned)-a
        end=b
    if (moves!=steps or first is None or end<returned or last_kind!="move" or
            not 0<occupied<=returned-first+1e-6):
        raise ValueError("Unverified survey advance or idle end")
    return dict(site=steps[0],sites=steps,origin=origin,after=returned,return_at=returned,
                moved_s=occupied,joined_delay_s=returned-first)


def replay_wait(ep,*,feedback=True,hold_prefix=False,hold_direct=True,hold_front=False):
    root=ep.parent
    config=read(root/"registration.json")["config"]
    observed=audit(ep,config)
    verified=branch(ep)
    if not verified["supported"]:
        return dict(method=ep.name,supported=False,reason="Could not reproduce the original trajectory")
    if not config["policy"].get("pause_shown"):
        raise ValueError("No separate issue boundary")
    grade=read(ep/"grade.json")
    audit_log=timing_and_adoption(ep,config,grade)
    actual={(x["step"],x["site"]):x for x in audit_log["advances"]}
    jobs,body,_=clock_data(ep)
    ordinary=departure.advance
    dispatch=shared_transit.attempt
    routed={v["call"]:v for v in audit_log.get("common_routes",[])}
    changed=[]
    front={}
    if hold_front:
        for (i,k),v in actual.items():
            if k.startswith("S"):
                front.setdefault(i,[]).append(k)
    def pay_front(loop,goal):
        i=loop.step
        if i not in front:
            return
        # This hook runs after the receipt and before the first physical
        # departure. No change to task interpretation, obligations or goal.
        start,end,_,_=jobs[i-1]
        robot=loop.robot
        located=robot.active()
        if (loop.model.calls!=i or loop.model.closed_at!=end or not robot.fresh()
                or robot.ledger.violations or robot.ledger.conflict
                or goal!=front[i][0] or not robot.ledger.permits(goal)):
            raise ValueError("Invalid delayed front departure")
        paid=front_delay(located,start,end,front[i],body)
        changed.append(dict(step=i,**paid))
        loop.model.paid_delay=sum(x["joined_delay_s"] for x in changed)

    def hold(loop,state,initial,signal,task):
        if not hold_prefix:
            return dispatch(loop,state,initial,signal,task)
        # The control waits at the source for any multi-target transit.
        # Only after the answer is actually received, charge the displaced
        # interval of the same route. A changed goal is not priced.
        answer=task.result()
        n=loop.step
        if n not in routed:
            return None
        v=routed[n]
        r=loop.robot
        move=answer.get("action") or {}
        if (not v["delivered"] or v["source"]!=state.at or move.get("type")!="move"
                or r.resolve(move.get("goal"))!=v["target"] or r.active()!=state.at
                or not r.fresh() or not r.ledger.permits(v["target"]) or r.ledger.violations
                or state.at not in r.ledger.facts or r.ledger.conflict):
            raise ValueError("No matching response for the shared movement")
        a,b,_,step=jobs[n-1]
        leg=next((v for v in body if v[0]>=a),None)
        if not leg or leg[2:]!=("move","via-"+v["via"]) or step!=n:
            raise ValueError("Unsupported waiting leg")
        x,y=leg[:2]
        amount=delay_leg(x,y,b)
        if abs(amount-v["overlap_s"])>1e-6:
            raise ValueError("Inconsistent common leg timing")
        changed.append(dict(step=n,origin=state.at,site=v["via"],onward=v["target"],after=y,
                    return_at=b,moved_s=amount,joined_delay_s=amount,active_s=y-x))
        loop.model.paid_delay=sum(x["joined_delay_s"] for x in changed)
        return None

    def after(loop,job,choice,request,prior,origin,site,signal):
        if not hold_direct or not origin.startswith("D"):
            return ordinary(loop,job,choice,request,prior,origin,site,signal)
        if (choice.get("inserted") or request.get("pending_details") or request.get("pending_recheck")
                or not site.startswith("D") or request["scene_conditions"].get("dynamic") is not False):
            raise ValueError("Not a single static reading")
        # Hold the proposed command, not the camera backups that have already
        # happened. No dispatch duration is read before the actual reply.
        reply=job.result()
        r=loop.robot
        cmd=reply.get("action") or {}
        if (reply.get("report") or cmd.get("type")!="move" or r.resolve(cmd.get("goal"))!=site
                or r.ledger.violations or r.ledger.conflict or not r.fresh() or r.active()!=origin
                or not r.ledger.permits(site) or site in r.ledger.facts or origin not in r.ledger.facts
                or loop.step!=loop.model.calls):
            raise ValueError("Returned command not identical")
        step=loop.step
        if not feedback:
            return None
        if not r.single_leg(site):
            raise ValueError("Invalid execution state at new time")
        r.move(site,single=True)
        loop.held=r.observe()
        exposed=loop.held[0]["exposure"]
        a,b,_,n=jobs[step-1]
        issued=actual[step,site]
        selected=grade["evidence"][site]
        if (not issued["delivered"] or selected["exposure"]!=exposed or n!=step
                or selected["call"]!=step+1):
            raise ValueError("The exact image did not support the next decision")
        start=next(l for l,u,k,p in body if k=="move" and p==site and l>=a)
        end=next(u for l,u,k,p in body if k=="photo" and p==site and l==selected["camera"])
        if (not a<=start<end<=jobs[step][0] or
                any(k=="move" and p!=site and start<=l<end for l,u,k,p in body)):
            raise ValueError("Unsupported path to next camera")
        delta=delay_leg(start,end,b)
        changed.append(dict(step=step,origin=origin,site=site,after=end,return_at=b,
            moved_s=issued["real_overlap_s"],joined_delay_s=delta,active_s=end-start,call=selected["call"]))
        loop.model.paid_delay=sum(x["joined_delay_s"] for x in changed)
        # The existing controller emits its standard confirmed-arrival
        # feedback only AFTER the full motion and exposure, in both runs.
        return choice

    cfg=dict(config,policy=dict(config["policy"]))
    if ep.name=="without-approach":
        cfg["policy"]["measured_approach"]=False
    if ep.name=="prior-pricing":
        cfg["policy"].update(three_service=False,service_envelope=False)
    method={"without-approach":"flexed","fixed-separate":"fixed-separate","prior-pricing":"flexed"}.get(ep.name,"unchanged")
    with elapsed_prefix(),patch.object(departure,"advance",after),patch.object(shared_transit,"attempt",hold):
        r=replay(ep,cfg,read(Path(cfg["history"])),method,held_survey=pay_front if hold_front else None)
    result=dict(method=ep.name,feedback_held=feedback,supported=False,seal=digest(ep/"digests.json"),
                hold_prefix=hold_prefix,hold_direct=hold_direct,hold_front=hold_front,
                identical_calls=r["calls"],reason=r.get("reason"),changed=changed)
    if not r["supported"]:
        return result
    if not feedback:
        result.update(reason="Unpriced alternative feedback")
        return result
    expected=[(v["step"],k) for v in changed for k in v.get("sites",[v["site"]])]
    if hold_front and (not front or set(front)!={v["step"] for v in changed if "sites" in v}
            or any(not actual[n,k]["delivered"] or grade["evidence"][k]["call"]!=n+1
                   for n in front for k in front[n])):
        result.update(reason="No matching delivery of delayed fronts")
        return result
    remaining=[x for x in verified["advances"] if x not in expected]
    if ((hold_prefix and (not routed or set(routed)!={x["step"] for x in changed if "onward" in x}))
            or not changed or len(set(expected))!=len(expected) or len({v["step"] for v in changed})!=len(changed) or
            any(x not in verified["advances"] for x in expected) or remaining!=r["advances"]
            or any(verified[k]!=r[k] for k in ("path","calls","heard","fields","postponed"))):
        result.update(reason="Not the same trajectory except the delayed legs")
        return result
    # Discount only extra waits incurred before each dispatch. Test balances
    # at the original actual clock as well as in the online replay.
    slacks=[]
    for payment in r["balances"]:
        extra=sum(x["joined_delay_s"] for x in changed if max(x["after"],x["return_at"])<=payment["t"])
        if payment["available_sends"]<0 or payment["available_motion"]<=0:
            result.update(reason="No dispatch or motion margin")
            return result
        slacks.append(payment["slack_s"]-extra-cfg["policy"]["compute_ms"]/1000.)
    increase=sum(x["joined_delay_s"] for x in changed)
    adjusted=observed["elapsed_s"]+increase
    if not slacks or min(slacks)<=0 or adjusted>=cfg["deadline"]:
        result.update(reason="Insufficient time margin")
        return result
    result.update(supported=True,observed_s=observed["elapsed_s"],unchanged_fields=r["fields"],
                  min_slack_s=min(slacks),action_only_overlap_s=sum(x["moved_s"] for x in changed),
                  delay_s=increase,conditional_s=adjusted,conditional_fraction=increase/adjusted)
    return result


def study(root):
    results=[]
    for arm in read(root/"registration.json")["config"]["order"]:
        ep=root/arm
        if not read(ep/"grade.json")["strict"] or arm not in ("flexed","fixed-separate","without-approach","prior-pricing","without-history"):
            continue
        if arm!="without-history":
            for feedback in (False,True):
                results.append(replay_wait(ep,feedback=feedback))
        if any(v["event"]=="common-route-continued" for v in lines(ep/"private/robot/scheduler.jsonl")):
            for prefix,direct,front in ((True,False,False),(True,True,False),(False,False,True),
                                        (False,True,True),(True,False,True),(True,True,True)):
                results.append(replay_wait(ep,hold_direct=direct,hold_prefix=prefix,hold_front=front))
    return dict(rows=results,source=digest(Path(__file__)),
        scope="Static observed path and returned answers, excluding execution-clock differences only. "
              "The ordinary-move alternative can change the next message. Equivalent-feedback estimates "
              "apply only to accepted identical paths and hold service durations fixed. No new online trial.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    data=study(BASE/args.group)
    write(args.out,data)
    for v in data["rows"]:
        print(v["method"],v.get("feedback_held"),v.get("hold_prefix"),v.get("hold_direct"),
              v["supported"],v.get("reason"),v.get("delay_s"),v.get("conditional_s"))
