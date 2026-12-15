"""No network. Check a previously issued move against a pending terminal batch."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
from pathlib import Path
import re
from unittest.mock import patch

from research.flexed_v8 import deferred_leg
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import shell,distance
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_loop_contrast import replay
from scripts.flexed_v8_mobile_analysis import BASE,audit,clock_data


def terminal_history(prior):
    """Keep every offered terminal case including missing and changed replies.

    Only the originally sealed histories are used. Position and eligibility
    are assigned before the terminal reply. A later result defines the
    outcome of a *past* example and never a current control input.
    """
    rows=[]
    for file,sig in prior["sources"].items():
        p=Path(file)
        if p.name!="model_calls.jsonl" or not re.fullmatch("row-dev[0-9]{2}",p.parents[3].name):
            continue
        if digest(p)!=sig:
            raise ValueError("Unsealed prior")
        jobs=lines(p)
        if not any(v["input"].get("pending_surveys") for v in jobs):
            continue
        schedule=p.parent/"scheduler.jsonl"
        if digest(schedule)!=prior["sources"].get(str(schedule)):
            raise ValueError("Missing earlier authorization")
        log=lines(schedule)
        work={q["call"]:q for q in log if q["event"]=="work-update"}
        receipts={q["call"]:q for q in log if q["event"]=="receipt"}
        for i,q in enumerate(jobs):
            data=q["input"]
            front=data.get("pending_surveys")
            if not front or not i:
                continue
            prior_message=jobs[i-1].get("output") or {}
            previous=prior_message.get("action")
            if not deferred_leg.plain_move(previous) or prior_message.get("report"):
                continue
            dest=previous["goal"]
            if (not dest.startswith("D") or not work.get(i,{}).get("on_owed")):
                continue
            then=receipts.get(i)
            packet=[r["station"] for r in front]
            if (not then or [k for k in then["remaining"] if k.startswith("S")]!=packet
                    or dest not in then["remaining"] or not any(v["object_id"]==shell(dest)
                    and v["facts"].get("cracked") is True for v in data["records"])):
                continue
            moved=[v for v in log if v["event"]=="postponed" and v["step"]==i and v["site"]==dest]
            if len(moved)!=1 or not then["t"]<=moved[0]["t"]<=q["dispatched_monotonic_seconds"]:
                continue
            error=(q.get("error") or {}).get("code")
            if error:
                if error not in ("timeout","network_error"):
                    raise ValueError("Unclassified previous service")
                status=error
            else:
                ack=receipts.get(i+1,{})
                result=q.get("output") or {}
                cmd=result.get("action",{})
                agree=all(work[i].get(k)==work.get(i+1,{}).get(k)
                          for k in ("on_order","on_owed","scope","on_pair","on_pair_leg","local","finish"))
                valid=all(k["station"] in ack.get("accepted",[]) and
                    any(f.get("object_id")==k["station"] and f.get("evidence_image_id")==k["image_id"]
                        and type(f.get("facts",{}).get("cracked")) is bool for f in result.get("records",[]))
                    for k in front)
                same=deferred_leg.plain_move(cmd) and cmd["goal"]==dest and not result.get("report")
                status="use" if (valid and agree and same and dest in ack.get("remaining",[])
                         and not ack.get("violations") and not ack.get("conflict")) else "restore"
            poses=data["scene_conditions"]["service_poses"]
            length=distance(poses[packet[-1]],poses[dest])
            rows.append(dict(group=p.parents[3].name,width=len(packet),status=status,meters=length,
                             owed=sum(k.startswith("D") for k in then["remaining"]),
                              seconds=q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"]))
    return rows


def roundtrips(prior):
    """Use paired S to D to S observations, including all intermediate hops."""
    samples=[]
    for f,sig in prior["sources"].items():
        p=Path(f)
        if p.name!="flight.jsonl" or not re.fullmatch("row-dev[0-9]{2}",p.parents[3].name):
            continue
        if digest(p)!=sig:
            raise ValueError("A registered flight has changed")
        log=lines(p)
        poses=log[0]["goals"]
        last=None
        moves=[]
        for v in log:
            if v["event"]=="move_start":
                if last:
                    raise ValueError("Nested move in a single vehicle")
                last=v
            if v["event"] not in ("move_failure","move_end"):
                continue
            if not last or last["key"]!=v["key"] or v["t"]<last["t"]:
                raise ValueError("Cannot reconstruct historical transfer")
            moves.append((v["key"],v["t"]-last["t"],v["event"]=="move_end"))
            last=None
        for i,(start,t,ok) in enumerate(moves):
            if not start.startswith("S") or not ok:
                continue
            j=i+1
            while j<len(moves) and moves[j][0].startswith("via-"):
                j+=1
            if j>=len(moves) or not moves[j][0].startswith("D"):
                continue
            k=j+1
            while k<len(moves) and moves[k][0].startswith("via-"):
                k+=1
            if k>=len(moves) or moves[k][0]!=start:
                continue
            samples.append(dict(group=p.parents[3].name,meters=distance(poses[start],poses[moves[j][0]]),
                                forward=sum(v[1] for v in moves[i+1:j+1]),outward_legs=j-i,
                                undo=sum(v[1] for v in moves[j+1:k+1]),inward_legs=k-j,
                                complete=all(v[2] for v in moves[i+1:k+1])))
    return samples


def approach_history(prior,through):
    """Package previous ordinary motions and responses before the next dispatch."""
    if type(through) is not int or not 1<=through<99 or not prior.get("sources"):
        raise ValueError("Missing bound on historical support")
    for src in prior["sources"]:
        if any(re.fullmatch("row-dev[0-9]+",part) and not 1<=int(part[7:])<=through
               for part in Path(src).parts):
            raise ValueError("Current or future trajectory in past exposure costs")
    return dict(postponed_fronts=terminal_history(prior),confirmed_roundtrips=roundtrips(prior))


def dialogue(folder,cfg,prior,policy):
    """Replace just the last-leg selector, never the received work or plan."""
    original=deferred_leg.choice
    log=lines(folder/"private/flight/flight.jsonl")
    journal=lines(folder/"private/robot/scheduler.jsonl")
    calls=lines(folder/"private/robot/model_calls.jsonl")
    seen=[]
    def charge(loop,signal,exposure):
        frame,=[v for v in log if v["event"]=="camera_end" and v["name"]==exposure]
        actual=loop.robot.flight.frames[exposure]
        if actual["sha256"]!=frame["sha256"]:
            raise ValueError("Unmatched spare exposure")
        # Only the elapsed age of the request is available at that point.
        ready,=[e for e in journal if e["event"]=="sweep-spare" and
                e["step"]==loop.step and e["exposure"]==exposure]
        if ready["t"]<frame["t"] or ready["site"]!=frame["key"]:
            raise ValueError("Unavailable terminal reserve")
        return ready["t"]-calls[loop.step-1]["dispatched_monotonic_seconds"]
    def choose(s,group,target,tail,costs,opt,mode):
        if policy not in ("flexed","without-history","transfer","stress"):
            raise ValueError("Unknown control")
        priced=dict(opt,transfer_deferred_intent=policy in ("transfer","stress"),
                    stress_deferred_undo=policy=="stress")
        d=original(s,group,target,tail,costs,priced,
                   "without-history" if policy=="without-history" else "flexed")
        seen.append(dict(proof=d["proof"],why=d["why"],age=s.age))
        return d
    options=dict(cfg,policy=dict(cfg["policy"],resume_deferred_leg=True))
    with patch.object(deferred_leg,"choice",choose),patch.object(deferred_leg,"age",charge):
        r=replay(folder,options,prior,"unchanged")
    return dict(terminal_policy=policy,checks=seen,result=r)


def timing(folder,cfg,before,experiment):
    row=experiment["result"]
    if not row["supported"] or not before["supported"]:
        return dict(supported=False,why="new-request-or-route")
    if any(row.get(k)!=before.get(k) for k in ("fields","calls","path","heard","postponed","feedback_calls")):
        return dict(supported=False,why="changed-work")
    if any(b["slack_s"]<=0 or b["available_motion"]<=0 or b["available_sends"]<0 for b in row["balances"]):
        return dict(supported=False,why="old-limits")
    if row["advances"]==before["advances"]:
        return dict(supported=True,why="unchanged",credit_s=0.)
    changed=row.get("deferred_legs",[])
    if [q["event"] for q in changed]!=["deferred-leg-choice","deferred-leg-arrived","deferred-leg-used"]:
        return dict(supported=False,why="unaccounted-leg")
    selected,arrival,used=changed
    i=selected["step"]
    goal=selected["site"]
    if (not selected["proof"]["ok"] or used["site"]!=goal or arrival["site"]!=goal or
            row["advances"]!=before["advances"]+[(i,goal)]):
        return dict(supported=False,why="unconfirmed-leg")
    grade=read(folder/"grade.json")
    jobs,body,open_action=clock_data(folder)
    charge=selected["proof"]
    a,b,_,_=jobs[i-1]
    effect=[(v,w,k,s) for v,w,k,s in body if a<=v<jobs[i][0]]
    if (open_action or [(k,s) for _,_,k,s in effect]!=
            [("photo",selected["at"]),("move",goal),("photo",goal)] or
            not effect[0][1]<b<=effect[1][0]<effect[1][1]<=effect[2][0]
            or grade["evidence"][goal]["call"]!=i+1
            or effect[0][1]-a>selected["age"]):
        return dict(supported=False,why="unsupported-event-cut")
    initial=lines(folder/"private/flight/flight.jsonl")[0]
    paid=a+selected["age"]
    # Keep the existing shutter, issue no new request and require the
    # target photograph after the answer even on an earlier arrival.
    flown=sum(z-t for t,z,k,s in body if k=="move" and z<=paid)
    fee=cfg["policy"]["compute_ms"]/1000.
    slack=dict(seconds=initial["until"]-paid-charge["seconds"]-fee,
               motion=cfg["motion_budget"]-flown-charge["motion"],
               slots=cfg["per_arm"]-i-charge["sends"])
    if paid>=b or slack["seconds"]<=0 or slack["motion"]<=0 or slack["slots"]<0:
        return dict(supported=False,why="unpaid-at-original-time")
    travel=effect[1][1]-effect[1][0]
    left=b-paid
    credit=min(travel,max(0.,left-fee))
    return dict(supported=True,why="one-resumed-move",service_s=b-a,spare_and_setup_s=paid-a,
                travel_s=travel,remaining_s=left,computation_s=fee,credit_s=credit,
                original_s=grade["elapsed_s"],conditional_s=grade["elapsed_s"]-credit,slack=slack)


def sealed(group):
    base=BASE/group
    manifest=read(base/"registration.json")
    cfg=manifest["config"]
    p=Path(cfg["history"])
    if digest(p)!=manifest["files"][str(p)]:
        raise ValueError("Unverified pre-action prior")
    prior=read(p)
    if any(str(base)+"/" in x for x in prior["sources"]):
        raise ValueError("Leak from active episode")
    prior.update(approach_history(prior,int(group[7:])-1))
    folder=base/"early-group"
    actual=audit(folder,cfg)
    if not actual["passed"]:
        return dict(group=group,supported=False,why="failed-original-task")
    first=replay(folder,cfg,prior,"unchanged")
    experiments=[]
    for policy in ("without-history","flexed","transfer","stress"):
        record=dialogue(folder,cfg,prior,policy)
        record["timing"]=timing(folder,cfg,first,record)
        experiments.append(record)
    return dict(group=group,method="early-group",baseline=first,experiments=experiments,
                history=digest(p),original=digest(folder/"digests.json"),prior=prior["postponed_fronts"],
                roundtrips=prior["confirmed_roundtrips"],
                scope="Post-seal fixed trajectory sensitivity with an original early-group prefix. "
                      "Public distance checks proxy direct map admission. No new timing or response.")

def exercise(opt,*,pattern=(False,False),behavior="confirm",requested=True,omitted=(),enabled=True,
             profile=None,terminal="without-history"):
    """Identical early-group prefix, opposing instructions after the last group."""
    from scripts.flexed_v8_sweep_lab import trial,Respond
    from scripts.flexed_v8_mobile_repair_loop import HISTORY
    from research.flexed_v8 import mobile_execution as control
    from time import monotonic
    outcomes=[]
    taps=[]
    shutter=[]
    last=[]
    class Actor(Respond):
        def request(self,prompt,data,images):
            group=tuple(k["station"] for k in data.get("pending_surveys",()))
            self.delay=.064 if group or self.calls==1 else 0.
            if group==("S4","S5") and behavior=="fast":
                self.delay=0.
            answer=super().request(prompt,data,images)
            if group==("S2","S3") and requested and self.done.get("S3") is True:
                answer["action"]=dict(type="move",goal="D3")
            if group==("S4","S5"):
                if behavior=="revoke":
                    answer["work"]=dict(self.scope,on_owed="cancel")
                if behavior=="urgent":
                    answer["action"]["immediate"]=True
                if behavior=="confirm" and not omitted:
                    answer["action"]=dict(type="move",goal="D3")
                if behavior=="malformed":
                    answer["action"]["immediate"]=None
                if behavior=="omit":
                    answer["action"]=dict(type="record")
                last.append(monotonic())
            return answer
    class Monitor(control.RowRobot):
        def log(self,event,**data):
            if event.startswith("deferred-leg-"):
                outcomes.append(dict(event=event,**data))
            if event=="sweep-ready" and tuple(data["group"])==("S4","S5"):
                if behavior=="tight":
                    self._end=min(self._end,monotonic()+570.)
                if behavior=="no-motion":
                    self.motion_limit=self.flight.motion+122.
            super().log(event,**data)
        def observe(self):
            if self.active().startswith("D"):
                shutter.append((self.active(),monotonic()))
            return super().observe()
        def move(self,key,**kwargs):
            if key.startswith("D"):
                taps.append((key,monotonic(),self.ledger.permits(key)))
            return super().move(key,**kwargs)
    baseline=deferred_leg.choice
    def pick(s,group,dest,tail,costs,local,method):
        return baseline(s,group,dest,tail,costs,local,terminal)
    history=HISTORY if profile is None else profile
    with patch.object(control,"RowRobot",Monitor), patch.object(deferred_leg,"choice",pick):
        r=trial(history,(False,False,True)+tuple(pattern),missed=omitted,behavior=behavior,
                actor_type=Actor,method="without-history",
                **dict(opt,earliest_group=True,resume_deferred_leg=enabled))
    if len(last)!=1 or any(not allowed for _,_,allowed in taps):
        raise ValueError("Missing final read or an unreleased approach")
    pre=[k for k,t,_ in taps if t<last[0]]
    before=[k for k,t in shutter if t<last[0]]
    if before or any(k!="D3" or not requested for k in pre):
        raise ValueError("Unauthorized earlier image or movement")
    return dict(behavior=behavior,asked=requested,terminal=terminal,enabled=enabled,case=list(pattern),
                pending=pre,early_photos=before,shutters=[k for k,_ in shutter],
                events=outcomes,**{k:r[k] for k in ("complete","dispatches","questions","order","records")})

def bank(opt):
    for bits in product((False,True),repeat=2):
        for enabled in (False,True):
            yield exercise(opt,pattern=bits,behavior="confirm",enabled=enabled)
            yield exercise(opt,pattern=bits,behavior="different",enabled=enabled)
    for event in ("urgent","revoke","malformed","tight","no-motion","fast"):
        yield exercise(opt,pattern=(True,False),behavior=event)
    yield exercise(opt,requested=False)
    for fields in (("S4",),("S5",),("S4","S5")):
        yield exercise(opt,behavior="omit",omitted=fields)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--sealed",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    cfg=Path("config/flexed_v8_mobile_23.json")
    sources=[Path(__file__),cfg,Path("scripts/flexed_v8_loop_contrast.py"),
             Path("scripts/flexed_v8_sweep_lab.py"),*sorted(Path("research/flexed_v8").glob("*.py"))]
    sha={str(k):digest(k) for k in sources}
    out=dict(files=sha,loads=list(bank(read(cfg)["policy"])),sends=0,
             scope="Controlled answers only. No metric substitution for a real task.")
    if args.sealed:
        out["historical"]=sealed("row-dev23")
    out["changed"]=[p for p,d in sha.items() if digest(Path(p))!=d]
    write(args.out,out)
    print("Control",sum(t["complete"] for t in out["loads"]),"/",len(out["loads"]))
    if args.sealed:
        for t in out["historical"]["experiments"]:
            print(t["terminal_policy"],t["timing"])
    if out["changed"] or not all(t["complete"] for t in out["loads"]):
        raise SystemExit("Review required")


if __name__=="__main__":
    main()
