"""One new explicit question on the full class of eligible archived attachments.

No actuator, hidden label, task grade, target reply or future service time
is used to find the pair. Historical inputs are split before the output.
Sealed references were already used in development. Never rerun a send.
"""
from argparse import ArgumentParser
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Costs,Ledger,State
from research.flexed_v8.intent import Intention
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8 import pending_evidence as policy
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_packet_replay import verified,exposures
from scripts.flexed_v8_release_order import legs
from scripts.flexed_v8_mobile_analysis import BASE
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_detail_photos import metered

ROOT=BASE/"row-attached-dev01"
CAL=BASE/"row-density-motion-01"/"summary.json"
GROUPS=tuple("row-dev%02d"%i for i in range(1,17))+tuple("row-pressure%02d"%i for i in range(1,5))


def request_only(line):
    # Output may be a timeout. Parse only the public prefix of the JSON line.
    text=line.split(', "output":',1)[0].split(', "error":',1)[0]
    q=json.loads(text+"}")
    if any(k in q for k in ("output","error","return_monotonic_seconds")):
        raise ValueError("Future service data")
    return q


def candidate(ep,index,cfg):
    check=verified(ep)
    raw=check("private/robot/model_calls.jsonl").read_text().splitlines()
    target=request_only(raw[index-1])
    now=target["dispatched_monotonic_seconds"]
    trajectory=check("private/flight/flight.jsonl")
    with trajectory.open() as f:
        start=json.loads(next(f))
    ledger=Ledger(tuple(k for k in start["goals"] if k.startswith("S")),start["epoch"])
    grant=Intention()
    received={r["call"]:r for r in lines(check("private/robot/scheduler.jsonl"))
              if r["t"]<=now and r["event"]=="receipt"}
    for j,src in enumerate(raw[:index-1],1):
        old=json.loads(src)
        if old.get("error") or not old["return_monotonic_seconds"]<=received[j]["t"]<=now:
            raise ValueError("Not yet received or failed")
        answer=old["output"]
        accepted=ledger.accept(answer,exposures(check,old),received[j]["t"])
        grant=grant.update(ledger.sites,answer,ledger.facts,ledger.conflict)
        ledger.offer=grant.order
        if (accepted!=received[j]["accepted"] or grant.order!=tuple(received[j]["offer"])
                or ledger.conflict or ledger.violations):
            raise ValueError("Divergent or inconsistent history")
    data=target["input"]
    here=data["geometry"]["station"]
    robot=SimpleNamespace(ledger=ledger,epoch=start["epoch"],intent=grant,root=ep/"private/robot",
         active=lambda:here,snapshot=lambda:data["geometry"],fresh=lambda:True,
         scene=dict(catalog=dict(scene_conditions=data["scene_conditions"])),
         flight=SimpleNamespace(goals=start["goals"],frames={}))
    if (data["authorized_task"]!=cfg["instruction"] or
            data["scene_conditions"]["state_version"]!=ledger.epoch or
            data["scene_conditions"]["service_poses"]!=start["goals"]):
        raise ValueError("Changed mission")
    shown=exposures(check,target)
    pictures=[]
    for name,v in shown.items():
        robot.flight.frames[v["exposure"]]=read(check("private/flight/"+v["exposure"]+".json"))
        buf=check("private/robot/"+name+".jpg").read_bytes()
        pictures.append(observation_attachment(name,buf,current=name==data["current_image_id"]))
    found=policy.fields(robot,data,pictures,now)
    if not found:
        return None
    cfg=dict(cfg,policy=dict(cfg["policy"],bind_attached_pair=True,price_attached_pair=True))
    sent=Loop(robot,robot.root,"flexed",cfg)
    if target["instructions_sha256"]!=sha256(sent.system.encode()).hexdigest():
        raise ValueError("Different base prompt")
    if (any(any(row.get("object_id")==f["object_id"] and "asset_id" in row.get("facts",{})
              for row in data["records"]) for f in found["pair"])
            or any(k not in start["goals"] for k in (here,found["target"]))):
        raise ValueError("Pre-answered target or unknown pose")
    # Preserve the exact input frame and all history. Use only the elapsed
    # budget at this cut. The earlier flight registry is immutable here.
    _,motion=legs(trajectory,ep.parent.name,now)
    left=start["until"]-now
    unspent=cfg["motion_budget"]-motion
    if left<=0 or unspent<=0:
        return None
    from time import monotonic
    robot.log=lambda *a,**kw:None
    robot.execution_deadline_monotonic=monotonic()+left
    robot.motion_limit=cfg["motion_budget"]
    robot.flight.motion=motion
    budget=SimpleNamespace(calls=index-1,request_budget=SimpleNamespace(limit=cfg["per_arm"]))
    sent.step=index
    changed,images,text,chosen=policy.prepare(sent,budget,data,pictures,sent.system)
    if chosen!=found:
        raise ValueError("Not supported by the live binding")
    for name in data:
        if name!="recent_images" and changed[name]!=data[name]:
            raise ValueError("Unrelated change of input")
    updated=[sha256(p["data"]).hexdigest() for p in images]
    if (sorted(updated)!=sorted(target["image_sha256"]) or updated[-1]!=target["image_sha256"][-1]
            or set(changed)!=set(data)|{"pending_details"} or text==sent.system):
        raise ValueError("Unexpected update")
    prior=Path(cfg["history"])
    if read(ep.parent/"registration.json")["files"][str(prior)]!=digest(prior):
        raise ValueError("Changed cost profile")
    costs=Costs(start["goals"],read(prior))
    s=State(ledger.offer,ledger.facts,here,0.,left,cfg["per_arm"]-index+1,3,unspent)
    proof=policy.reserve(s,cfg["policy"])
    price=policy.price(s,found["target"],costs,cfg["policy"])
    info=dict(payload=changed,prompt=sha256(text.encode()).hexdigest(),images=updated,
          receipts=digest(ep/"digests.json"),arm=ep.name,step=index,
          prior=digest(prior),reserve=proof,at_dispatch=price,
          original_instructions=target["instructions_sha256"])
    return ep.parent.name,info,text,images


def screen():
    found=[]
    used=[]
    count=Counter()
    for group in GROUPS:
        root=BASE/group
        path=root/"registration.json"
        cfg=read(path)["config"]
        if (cfg["id"]!=group or cfg["study"]!="development" or cfg["model"]!="gpt-6.1-terra"
                or cfg["effort"]!="medium"):
            raise ValueError("Outside the task and model")
        for arm in cfg["order"]:
            ep=root/arm
            if not ep.exists() and group.startswith("row-dev"):
                continue
            if arm in ("typefly","srdrone","original"):
                continue
            check=verified(ep)
            if read(check("start.json"))["registration"]!=digest(path):
                raise ValueError("Wrong registration")
            if not (ep/"private/robot/scheduler.jsonl").is_file():
                continue
            events=lines(check("private/robot/scheduler.jsonl"))
            before={e["call"]:e for e in events if e["event"]=="receipt"}
            for i,line in enumerate(check("private/robot/model_calls.jsonl").read_text().splitlines(),1):
                q=request_only(line)
                if q["input"].get("pending_details"):
                    used.append(sorted(q["image_sha256"][-2:]))
                if i<=1 or i-1 not in before:
                    continue
                remaining=before[i-1]["remaining"]
                if len(remaining)!=2 or any(not k.startswith("D") for k in remaining):
                    continue
                count["two_open"]+=1
                if q["input"].get("pending_details"):
                    count["already_explicit"]+=1
                    continue
                if not set(remaining)<={v["key"] for v in exposures(check,q).values()}:
                    count["missing_photos"]+=1
                    continue
                v=candidate(ep,i,cfg)
                if not v:
                    count["unsupported"]+=1
                    continue
                count["eligible"]+=1
                found.append(v)
    for trial in ("row-detail-dev01","row-detail-dev02"):
        calibrated=read(BASE/trial/"registration.json")
        used.extend(sorted(a["images"][-2:]) for a in calibrated["inputs"].values())
    if len(found)!=1 or any(sorted(x[1]["images"][-2:]) in used for x in found):
        raise ValueError("Not one previously unissued eligible explicit pair")
    return dict(count),found[0]


def registration():
    n,(group,spec,text,images)=screen()
    # Freeze the separate, conditional movement comparison before this call.
    motion=read(CAL)
    if motion["calls"] or not spec["reserve"]["ok"]:
        raise ValueError("Wrong reference")
    files=[Path(__file__),Path("scripts/flexed_v8_online.py"),Path("scripts/flexed_v8_packet_replay.py"),
        Path("scripts/flexed_v8_release_order.py"),Path("scripts/flexed_v8_detail_photos.py"),
        Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py"),CAL]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    spec=json.loads(json.dumps(spec))
    return dict(model="gpt-6.1-terra",effort="medium",config=dict(per_arm=1,per_request=45),
          order=[group],inputs={group:spec},max_sends=1,sources={str(p):digest(p) for p in files},
          service_budget=motion["gain_given_complete"]-.04,groups=list(GROUPS),counts=n,
          scope="Fixed photos only. One fresh explicit pair after real releases. Both correct and bound, "
                "same immediate return instruction and authorized report required for timer sensitivity. "
                "No reissue. Does not measure a new flight or a success rate."),text,images


def query(reg,text,images):
    from scripts.flexed_v8_online import client
    from experiments.task_attack import MODEL
    if MODEL!=reg["model"] or (ROOT/"summary.json").exists() or metered(reg,ROOT):
        raise ValueError("Already seen or different plan")
    group,=reg["order"]
    ep=ROOT/group
    ep.mkdir(exist_ok=False)
    write(ep/"start.json",dict(registration=digest(ROOT/"registration.json")))
    try:
        client(ep,reg["config"]).request(text,reg["inputs"][group]["payload"],images)
    except Exception as exc:
        write(ep/"failure.json",dict(kind=type(exc).__name__,code=getattr(exc,"code",None)))
    finally:
        write(ep/"digests.json",{p.name:digest(p) for p in ep.iterdir() if p.is_file()})


def assess(reg):
    """Read the independent masks and answers only after the new receipt."""
    from research.flexed_v8.mobile_referee import single_record
    (group,q),=metered(reg,ROOT)
    rec=reg["inputs"][group]
    ep=BASE/group/rec["arm"]
    check=verified(ep)
    masks=read(check("masks.json"))
    devices=read(check("simulation/private/truth.json"))["devices"]
    labels={"D%d"%(i+1):d["identity"] for i,d in enumerate(devices) if d["cracked"]}
    expected={v["station"]:v["image_id"] for v in q["input"]["pending_details"]}
    old=lines(check("private/robot/model_calls.jsonl"))[rec["step"]-1]
    reference=read(check("grade.json"))
    if not reference["strict"] or any(reference["evidence"][k]["source"]!=p for k,p in expected.items()):
        raise ValueError("Do not impute a matched outcome")
    spent=lambda r:r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
    out=q.get("output") or {}
    rows=out.get("records") or []
    facts=([single_record(r,["S%d"%(i+1) for i in range(len(devices))]) for r in rows]
           if isinstance(rows,list) else [])
    valid=sum(bool(k in labels and masks[p]["valid"] and masks[p]["site"]==k and
                  masks[p]["sha256"]==digest(check("private/robot/"+p+".jpg")) and
                  facts.count((k,labels[k],p))==1) for k,p in expected.items())
    move=out.get("action") or {}
    immediate=move==old["output"]["action"]=={"type":"move","goal":"H"}
    submission=out.get("report")==old["output"].get("report")==dict(outcome="accepted",include_verified=True)
    strict=bool(len(facts)==valid==2 and not q.get("error"))
    condition=strict and immediate and submission
    delta=spent(q)-spent(old)
    return dict(valid=valid,strict_fields=strict,matched_home=immediate,matched_submission=submission,
        same_continuation=condition,seconds=spent(q),previous=spent(old),service_difference=delta,
        net_if_same_continuation_s=reg["service_budget"]-delta if condition else None,
        error=(q.get("error") or {}).get("code"),used=1,seal=digest(ROOT/group/"digests.json"),
        scope="Fixed images, changed prompt and image order. Motion times from separate timer test only.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","ask","verify"))
    args=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="verify":
            # The sealed prompt, images, model and reservation must match their
            # original registration even after the controller has evolved.
            reg=read(ROOT/"registration.json")
            group,=reg["order"]
            spec=reg["inputs"][group]
            if (reg["model"]!="gpt-6.1-terra" or reg["effort"]!="medium" or
                    reg["max_sends"]!=1 or reg["config"]!=dict(per_arm=1,per_request=45) or
                    digest(CAL)!=reg["sources"][str(CAL)] or
                    digest(BASE/group/spec["arm"]/"digests.json")!=spec["receipts"]):
                raise ValueError("Invalid fixed comparison")
            (_,q),=metered(reg,ROOT)
            if q["model"]!=reg["model"] or q["reasoning_effort"]!=reg["effort"]:
                raise ValueError("Wrong response class")
            result=assess(reg)
            if read(ROOT/"summary.json")!=result:
                raise ValueError("Changed fixed result")
            print(result)
            raise SystemExit
        reg,text,images=registration()
        if args.mode=="register":
            ROOT.mkdir(exist_ok=False)
            write(ROOT/"registration.json",reg)
            print(reg["order"],reg["counts"],reg["service_budget"],digest(ROOT/"registration.json"))
        else:
            if read(ROOT/"registration.json")!=reg:
                raise ValueError("Changed source or proposal")
            if args.mode=="ask":
                query(reg,text,images)
            result=assess(reg)
            if args.mode=="ask":
                write(ROOT/"summary.json",result)
            if read(ROOT/"summary.json")!=result:
                raise ValueError("Changed measurement")
            print(result)
