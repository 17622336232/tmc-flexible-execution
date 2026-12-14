"""Delay only a committed single-ID departure until its reply.

The comparison keeps earned backup exposures, task understanding, grants,
physical trajectory and ordinary successful feedback. It is a conditional
sensitivity on a static, sealed trace. No request, movement or score is
created for a different observation stream.
"""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from research.flexed_v8 import departure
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


def replay_wait(ep,*,feedback=True):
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
    calls=lines(ep/"private/robot/model_calls.jsonl")
    ordinary=departure.advance
    changed=[]
    def after(loop,job,choice,request,prior,origin,site,signal):
        if not origin.startswith("D"):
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
    method={"without-approach":"flexed","fixed-separate":"fixed-separate"}.get(ep.name,"unchanged")
    with elapsed_prefix(),patch.object(departure,"advance",after):
        r=replay(ep,cfg,read(Path(cfg["history"])),method)
    result=dict(method=ep.name,feedback_held=feedback,supported=False,seal=digest(ep/"digests.json"),
                identical_calls=r["calls"],reason=r.get("reason"),changed=changed)
    if not r["supported"]:
        return result
    if not feedback:
        result.update(reason="Unpriced alternative feedback")
        return result
    expected=[(v["step"],v["site"]) for v in changed]
    remaining=[x for x in verified["advances"] if x not in expected]
    if (not changed or len(set(expected))!=len(changed) or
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
        if not read(ep/"grade.json")["strict"] or arm not in ("flexed","fixed-separate","without-approach"):
            continue
        for feedback in (False,True):
            results.append(replay_wait(ep,feedback=feedback))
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
        print(v["method"],v["feedback_held"],v["supported"],v["reason"],v.get("delay_s"),v.get("conditional_s"))
