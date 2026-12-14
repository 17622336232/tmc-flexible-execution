"""An earlier rejection need not rule out a later, shorter legal sweep.

The prefix ends exactly at a real, held but not yet dispatched exposure.
Actual input/output of the later question and hidden assessments are not
loaded. All continuations are marked synthetic.
"""
from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import combinations_with_replacement,islice,product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch
import json

from experiments.task_attack.agent import run_agent
from research.flexed_v8 import mobile_execution as control,sweep
from research.flexed_v8.history import digest
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile import Costs,State,Ledger,detail
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_mobile_turn import Steps
from scripts.flexed_v8_sweep_clocks import brute
from scripts.flexed_v8_sweep_lab import Respond,Timeline


def earlier(file,until):
    with file.open() as stream:
        for line in stream:
            evt=json.loads(line)
            if evt["t"]>until:
                return
            yield evt


def restored(ep):
    sealed=read(ep/"digests.json")
    reg=read(ep.parent/"registration.json")
    cfg=reg["config"]
    def verified(file):
        if digest(file)!=sealed[str(file.relative_to(ep))]:
            raise ValueError("Changed archive")
        return file
    if read(ep/"start.json")["registration"]!=digest(ep.parent/"registration.json"):
        raise ValueError("Different controller")
    root=ep/"private/robot"
    raw=ep/"private/flight"
    events=[]
    with verified(root/"scheduler.jsonl").open() as stream:
        for line in stream:
            item=json.loads(line)
            events.append(item)
            if item["event"]=="survey-choice" and sum(k.startswith("S") for k in item["pending"])==4:
                break
        else:
            raise ValueError("No staged prefix")
    focus=events[-1]
    if not any(e["event"]=="sweep-rejected" and e["reason"]=="time" for e in events):
        raise ValueError("No initial rejection")
    observed=list(earlier(verified(raw/"flight.jsonl"),focus["t"]))
    initial=observed[0]
    prior=Path(cfg["history"])
    if digest(prior)!=reg["files"][str(prior)]:
        raise ValueError("Wrong clock archive")
    costs=Costs(initial["goals"],dict(read(prior),leg_span=cfg["policy"]["leg_span"]))
    order=tuple(k for k in initial["goals"] if k.startswith("S"))
    ledger=Ledger(order,initial["epoch"])
    active="H"
    held=None
    movement=0.
    for e in observed:
        if e["event"]=="move_start":
            start=e["t"]
        if e["event"]=="move_end":
            movement+=e["t"]-start
            costs.update(active,e["key"],e["t"]-start)
            active=e["key"]
        if e["event"]=="camera_end":
            stem=raw/e["name"]
            meta=read(verified(stem.with_suffix(".json")))
            data=verified(stem.with_suffix(".jpg")).read_bytes()
            if sha256(data).hexdigest()!=meta["sha256"] or meta["received"]>focus["t"]:
                raise ValueError("Bad prior exposure")
            costs.update(active,active,0.,photo=meta["received"]-meta["camera_begin"])
            if e["name"]==focus["first"]:
                held=dict(meta,exposure=e["name"],data=data)
    if not held or active!=held["key"] or focus["at"]!=active:
        raise ValueError("Not at the retained camera origin")
    with verified(root/"model_calls.jsonl").open() as file:
        prefix=[json.loads(s) for s in islice(file,focus["step"]-1)]
    intent=Intention()
    frames={}
    memory=[]
    receipts={v["call"]:v for v in events if v["event"]=="receipt"}
    for n,row in enumerate(prefix,1):
        question=row["input"]
        shown={}
        names=control.shown_ids(question)
        if len(names)!=len(row["image_sha256"]):
            raise ValueError("Missing source")
        for key,required in zip(names,row["image_sha256"]):
            stem=root/key
            frame=read(verified(stem.with_suffix(".json")))
            b=verified(stem.with_suffix(".jpg")).read_bytes()
            if (frame["exposure"]==held["exposure"] or frame["sha256"]!=required
                    or sha256(b).hexdigest()!=required or frame["received"]>row["dispatched_monotonic_seconds"]
                    or frame["epoch"]!=ledger.epoch):
                raise ValueError("Exposure mismatch")
            shown[key]=frame
            if key not in frames:
                frames[key]=frame
                memory.append((frame,dict(image_id=key,position=frame["position"],yaw=frame["yaw"],
                                          capture_ros=frame["ros_stamp"],data=b)))
        reply=row["output"]
        after=ledger.accept(reply,shown,receipts[n]["t"])
        intent=intent.update(ledger.sites,reply,ledger.facts,ledger.conflict)
        ledger.offer=intent.order
        if (set(after)!=set(receipts[n]["accepted"]) or list(intent.order)!=receipts[n]["offer"]
                or row["return_monotonic_seconds"]>receipts[n]["t"] or ledger.conflict or ledger.violations):
            raise ValueError("Earlier permissions disagree")
        if receipts[n].get("feedback_s") is not None:
            seconds=row["return_monotonic_seconds"]-row["dispatched_monotonic_seconds"]
            if seconds!=receipts[n]["feedback_s"]:
                raise ValueError("Clock mismatch")
            costs.feedback.append((question["geometry"]["station"],seconds))
    if not intent.on_owed or not intent.order or held["key"] in ledger.facts:
        raise ValueError("No remaining offer")
    s=State(intent.order,ledger.facts,active,0.,initial["until"]-focus["t"],cfg["per_arm"]-len(prefix),
            min(4,len(memory)+1),cfg["motion_budget"]-movement,verified_finish=intent.on_finish)
    if s.work()!=focus["pending"]:
        raise ValueError("Incomplete obligations")
    cfg["policy"].update(sweep_restart=True,joint_deadline_risk=True)
    return dict(config=cfg,state=s,costs=costs,ledger=ledger,intent=intent,held=held,memory=memory,
                receipt=len(prefix),source=digest(ep/"digests.json"),old=focus["selected"])


def oracle(ctx):
    """All prior positive/negative prefixes, suffixes and distributed misses."""
    state=ctx["state"]
    opt=ctx["config"]["policy"]
    path=state.order
    known=path[:-4]
    results=[]
    for prefix in product((False,True),repeat=len(known)):
        established=dict(zip(known,prefix))
        start=replace(state,facts=established)
        proof=sweep.reserve(start,opt)
        cases=bad=0
        maximum=(0.,0.,0)
        for later in product((False,True),repeat=4):
            positive=[k for k,b in zip(path,prefix+later) if b]
            valid=tuple(path[-4:])+tuple(detail(k) for k in positive)
            for n in range(4):
                for omissions in combinations_with_replacement(valid,n):
                    delay=brute(path,positive,omissions,opt,confirmed=known)
                    bound=tuple(proof[k] for k in ("seconds","motion","sends"))
                    cases+=1
                    maximum=tuple(map(max,zip(maximum,delay)))
                    bad+=int(any(x>y for x,y in zip(delay,bound)))
        if bad:
            raise ValueError("Underestimated the paid continuation")
        # Earlier IDs are neither deleted when still open nor charged twice.
        settled={**established,**{detail(k):"observed" for k in known if established[k]}}
        done=sweep.reserve(replace(start,facts=settled),opt)
        if done["owed"] or not done["ok"] or done["sends"]!=proof["sends"]-sum(prefix):
            raise ValueError("Incorrect credit to existing evidence")
        results.append(dict(earlier=prefix,cases=cases,actual_max=maximum,proof=proof,
                            boundary=[sweep.reserve(replace(start,sends=slots),opt)["ok"]
                                      for slots in (proof["sends"]-1,proof["sends"])]))
    return results


def branch(ctx,assignment,method="flexed",delay=.0):
    c=deepcopy(ctx)
    s=c["state"]
    cfg=c["config"]
    positive={**s.facts,**dict(zip(sweep.forward(s),assignment))}
    actor=Respond(tuple(positive[k] for k in s.order),(),"follow",delay)
    actor.calls=c["receipt"]
    actor.requests=[None]*actor.calls
    actor.done=dict(s.facts)
    actor.tried=set(s.facts)
    start=monotonic()-(cfg["deadline"]-s.remaining)
    with TemporaryDirectory() as room,patch.object(control,"upstream",return_value=SimpleNamespace(SYSTEM="local")):
        root=Path(room)
        actor.directory=root
        flight=Steps(root/"simulation",c,None)
        robot=control.RowRobot(flight,c["costs"].prior,cfg,root)
        robot.ledger=c["ledger"]
        robot.intent=c["intent"]
        robot.costs=c["costs"]
        robot.costs.update=lambda *a,**kw:None
        robot.bind(actor)
        loop=control.Loop(robot,root,method,cfg)
        loop.model=actor
        loop.step=c["receipt"]
        loop.held=c["held"],dict(robot.snapshot(),station=s.at)
        views=[]
        for frame,view in c["memory"]:
            (root/(view["image_id"]+".jpg")).write_bytes(view["data"])
            write(root/(view["image_id"]+".json"),frame)
            views.append(view)
        previous=list(robot.ledger.rows.values())
        begin=monotonic()
        evid=[]
        for row in previous:
            key,val=next(iter(row["facts"].items()))
            src=row["evidence_image_id"]
            pic=next(v for v in views if v["image_id"]==src)
            evid.append(dict(object=row["object_id"],field=key,value=val,photo=src,
                       image_sha256=sha256(pic["data"]).hexdigest(),available_monotonic=begin,
                       valid_until_monotonic=start+cfg["deadline"]))
        report,stats=run_agent(robot,cfg["instruction"],root,lambda *a,**kw:None,cfg["deadline"],
            model=actor,trace=Timeline(root/"timeline.jsonl"),episode_started=start,step_offset=actor.calls,
            prior_views=views,prior_records=previous,prior_evidence=evid,observe_next=loop.observe,
            released_views=loop.release,record_adapter=lambda v:v,decision_pipeline=loop.decide)
        log=lines(root/"scheduler.jsonl")
        used=[row["evidence_image_id"] for row in report["records"]]
        first=next(v for v in log if v["event"]=="survey-choice")
        rejected=[v.get("reason") for v in log if v["event"]=="sweep-rejected"]
        packets=[v for v in log if v["event"]=="paired-input"]
        issued=actor.requests[c["receipt"]]
        evidence=(issued.get("pending_surveys") or [{}])[0].get("image_id",issued["current_image_id"])
        real=(read(root/(evidence+".json"))["exposure"]==c["held"]["exposure"]
              and digest(root/(evidence+".jpg"))==c["held"]["sha256"])
        if not real:
            raise ValueError("Lost held photograph")
        complete=bool(report["outcome"]=="accepted" and flight.active=="H"
            and robot.ledger.permits("H") and not robot.ledger.violations
            and robot.ledger.facts==actor.done and len(used)==len(s.order)+sum(positive.values())
            and evidence in used and stats["calls"]<=cfg["per_arm"])
        return dict(method=method,mask="".join(str(int(v)) for v in assignment),complete=complete,
                    sent=stats["calls"],used_held=evidence in used,cntrl=first["selected"],rejected=rejected,
                    requests=actor.issued,packets=len(packets),delayed=bool(delay),
                    adopted=sum(field["image_id"] in used for v in packets for field in v["fields"]),
                    extra=sum(v["event"]=="sweep-spare" for v in log),overhead=first["compute_s"])


def holdout(ep,subsequent):
    ctx=restored(ep)
    result=oracle(ctx)
    sets=[]
    for mode in ("earlier","updated","fixed","no-restart"):
        c=deepcopy(ctx)
        if mode in ("updated","fixed"):
            c["costs"].prior=read(subsequent)
        method="without-history" if mode=="fixed" else "flexed"
        if mode=="no-restart":
            c["config"]["policy"]["sweep_restart"]=False
        s=c["state"]
        test=sweep.propose(s,c["costs"],c["config"]["policy"],method,True)
        cases=[branch(c,b,method) for b in product((False,True),repeat=4)]
        for b in ((False,)*4,(True,)*4):
            cases.append(branch(c,b,method,delay=.055))
        sets.append(dict(mode=mode,first=test,cases=cases))
    return dict(source=ctx["source"],first_facts=len(ctx["state"].facts),
                updated_history=digest(subsequent),proofs=result,scenarios=sets,
                scope="Real prefix only. Updated-clock condition is retrospective stress, not information available in the recorded decision. Synthetic later replies and camera tokens.")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("ep",type=Path)
    p.add_argument("subsequent",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if args.out.exists():
        p.error("Existing results")
    report=holdout(args.ep,args.subsequent)
    write(args.out,dict(report,script=digest(Path(__file__))))
    print([(q["earlier"],q["cases"],q["proof"]["ok"],q["proof"]["sends"]) for q in report["proofs"]])
    for q in report["scenarios"]:
        cases=q["cases"]
        print(q["mode"],q["first"]["why"],sum(v["complete"] for v in cases),len(cases),
              sum(v["adopted"] for v in cases),sum(v["extra"] for v in cases))
