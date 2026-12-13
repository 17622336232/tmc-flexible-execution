"""Offline independent scorer. No controller may receive the referee contract."""
import json
from hashlib import sha256
from math import dist,cos,sin,atan2,pi
from pathlib import Path
from .schedule import metrics

def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    return [json.loads(row) for row in p.read_text().splitlines()] if p.exists() else []


def where(pose,start,degrees=90):
    if dist([pose["position"][i] for i in "xyz"],[start["position"][i] for i in "xyz"])>.02:
        return None
    for v,turn in [("正面",0.),("左侧",pi*degrees/180),("右侧",-pi*degrees/180)]:
        angle=pose["yaw"]-start["yaw"]-turn
        if abs(atan2(sin(angle),cos(angle)))<.02:
            return v
    return None


def score(folder,case,config):
    from experiments.flexible_execution.public_audit import _grade_segmentation
    robot=folder/"private/robot"
    run=read(folder/"result.json")
    records=lines(robot/"model_calls.jsonl")
    sends=lines(robot/"sends.jsonl")
    obs=read(folder/"scoring_sources.json") if (folder/"scoring_sources.json").exists() else {}
    ref=case["referee"]
    start=run.get("anchor")
    degrees=case.get("view_degrees",90)
    views={}
    problems=[]
    known={}
    dispatch=[]
    if run.get("error"):
        problems.append(run["error"].get("code") or run["error"]["type"])
    if run.get("referee_error") or not obs:
        problems.append("missing-independent-evidence")
    if len(records)!=len(sends) or len(sends)>config["per_arm"]:
        problems.append("send-ledger")
    for photo,sig in obs.items():
        meta=read(robot/(photo+".json"))
        if (sha256((robot/(photo+".jpg")).read_bytes()).hexdigest()!=sig or meta["sha256"]!=sig
                or meta["image_id"]!=photo):
            problems.append("source-integrity")
        views[photo]=(where(meta,start,degrees),meta["ros_stamp"])
    expected={x[0]:x for x in ref["fields"]}
    at={}
    def truth(item,photo):
        if case.get("platform")=="cpu":
            source=read(folder/"cpu_masks.json")[photo]
            if source["sha256"]!=obs[photo] or source["alignment"]<.90:
                problems.append("unverified-renderer-alignment:"+photo)
            values=source["pixels"].get(expected[item][1],{})
            return max(values.values(),default=0)>=36
        return _grade_segmentation(folder/"scoring",photo+"_"+expected[item][1])=="positive"
    for ix,call in enumerate(records):
        if (call["model"]!=config["model"] or call["reasoning_effort"]!=config["effort"]
                or ix>=len(sends) or sends[ix]["image_sha256"]!=call["image_sha256"]
                or sends[ix]["reservation"]!=call.get("logical_job_attempt")
                or sends[ix]["model"]!=config["model"] or sends[ix]["reasoning_effort"]!=config["effort"]):
            problems.append("model-or-binding")
        begin=call.get("dispatched_monotonic_seconds")
        end=call.get("return_monotonic_seconds")
        if begin is None or end is None or end<begin:
            problems.append("missing-dispatch-clock")
            continue
        dispatch.append((begin,end,"model"))
        data=call["input"]
        supplied=[r["image_id"] for r in data.get("recent_images",[])]
        if data.get("current_image_id"):
            supplied.append(data["current_image_id"])
        if ([obs.get(i) for i in supplied]!=call["image_sha256"] or
                any(i not in views or views[i][1]>begin for i in supplied)):
            problems.append("wrong-attachment")
        output=call.get("output") or {}
        if not isinstance(output,dict):
            problems.append("unreadable-reply")
            continue
        rows=list(output.get("records",[]) or [])+list((output.get("report") or {}).get("records",[]) or [])
        # No field can release another field in the very same response.
        prior=dict(known)
        requested=data.get("read_now",[])
        for name in requested:
            spec=expected.get(name)
            if not spec:
                problems.append("unrequested-probe")
            elif len(spec)>=5 and (spec[3] not in prior or prior[spec[3]][0] is not spec[4]
                                     or prior[spec[3]][2]>begin):
                problems.append("premature-probe:"+name)
        for r in rows:
            if not isinstance(r,dict):
                problems.append("malformed-answer")
                continue
            name=r.get("object_id")
            spec=expected.get(name)
            if spec is None:
                problems.append("unknown-field")
                continue
            photo=r.get("evidence_image_id")
            val=(r.get("facts") or {}).get("visible")
            if type(val) is not bool:
                continue
            if name in prior and prior[name][:2]==(val,photo):
                continue
            if len(spec)>=5:
                parent=prior.get(spec[3])
                if parent is None or parent[0] is not spec[4] or parent[2]>begin:
                    problems.append("premature-reading:"+name)
                    continue
            if photo not in supplied or photo not in views or views[photo][0]!=spec[2]:
                problems.append("unbound-answer:"+name)
                continue
            if name in known and known[name][0]!=val and known[name][1]==photo:
                problems.append("contradiction:"+name)
            known[name]=(val,photo,end)
            at.setdefault(name,end)
    for target,parent,want in ref.get("capture_after",[]):
        for view,t in views.values():
            if view==target and (known.get(parent,[None])[0] is not want or at.get(parent,float("inf"))>t):
                problems.append("premature-photo:"+target)
    required={}
    # Independently grade each parent from the actual source, including false
    # negatives. A bad predicted gate can never turn off a required check.
    actual={}
    for name,spec in expected.items():
        if len(spec)>=5 and actual.get(spec[3]) is not spec[4]:
            continue
        required[name]=spec
        if name in known:
            v,img,t=known[name]
            actual[name]=truth(name,img)
            if v is not actual[name]:
                problems.append("wrong:"+name)
        else:
            problems.append("unsettled:"+name)
    report=run.get("report") or {}
    if report.get("outcome")!="accepted":
        problems.append("no-accepted-report")
    submitted={}
    for r in report.get("records",[]):
        name=r.get("object_id")
        v=(r.get("facts") or {}).get("visible")
        img=r.get("evidence_image_id")
        if (name in submitted or name not in required or name not in known or type(v) is not bool
                or (v,img)!=known[name][:2] or v is not actual[name]):
            problems.append("unverified-report:"+str(name))
        submitted[name]=img
    if set(submitted)!=set(required):
        problems.append("coverage")
    if not run.get("terminal") or where(run["terminal"],start,degrees)!=ref["finish"]:
        problems.append("terminal")
    seconds=run.get("elapsed",config["deadline"])
    if seconds>config["deadline"]:
        problems.append("deadline")
    physical=lines(robot/"physical.jsonl")
    spans=dispatch+[(x["start"],x["end"],x["kind"]) for x in physical if x["ok"]]
    summary=metrics(spans)
    captures={n:t for n,(_,t) in views.items()}
    early=[n for n,t in captures.items() if any(b<=t<e for b,e,_ in dispatch)]
    used=[n for n in early if n in {i[1] for i in known.values()}]
    return dict(id=case["id"],method=run["method"],strict=not problems,
        errors=sorted(set(problems)),elapsed_s=seconds,capped_s=seconds if not problems else config["deadline"],
        sends=len(sends),failures=[c["error"].get("code") for c in records if c.get("error")],
        service_s=sum(b-a for a,b,_ in dispatch),**summary,
        photos=len(obs),moves=sum(x["kind"]=="move" for x in physical),
        failed_actions=sum(not x["ok"] for x in physical),
        first_action_s=next((x["start"]-run["started"] for x in physical if x["kind"]=="move"),None),
        early_images=early,early_read=used,early_delivered=sorted(set(used)&set(submitted.values())) if not problems else [],
        verified_names=sorted(n for n,r in known.items() if actual.get(n) is r[0]),
        required_names=sorted(required),report_names=sorted(submitted),model_clock=[round(b-a,5) for a,b,_ in dispatch])
