"""Metered development on previously authorized simulation photos.

This executable never reads evaluation labels. Each query has an exclusive
directory and one transport reservation. A changed instruction or image
invalidates admission; unsuccessful requests are not reissued.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import fcntl

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.history import digest
from research.flexed_v8.referee import read,lines
from research.flexed_v8.attachments import shown_ids
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_joint_protocol import BASE,LIMIT,positions,admission,trial
from scripts.flexed_v8_material_protocol import controls
from scripts.flexed_v8_sensor_projection import packet,digest_json,VERSION

ROOT=BASE/"camera-contract-01"
PHASES=(("incidents",((75,"S"),(76,"S"))),
        ("released",((74,"D"),(72,"D"),(68,"D"),(65,"D"))),
        ("counts",((68,"S"),(62,"S"),(59,"S"))),
        ("passages",((66,"S"),(64,"S"),(55,"S"))))
BOUND=45
DEPENDENCIES=(Path(__file__),Path("scripts/flexed_v8_sensor_projection.py"),
              Path("scripts/flexed_v8_sensor_report.py"),Path("research/flexed_v8/inspection_referee.py"),
              Path("scripts/flexed_v8_online.py"),Path("scripts/flexed_v8_joint_protocol.py"),
              Path("scripts/flexed_v8_material_protocol.py"),Path("experiments/task_attack/model.py"),
              Path("experiments/flexible_execution/request_budget.py"),
              Path("bridge/uav_bridge/responses_transport.py"),Path("research/flexed_v8/inspection.py"),
              Path("docs/FLEXED_V8_SENSOR_CONTRACT.md"))


def available(n,section):
    """First actual submission per site, with a fresh check of historical release.

    An image is chosen by original request order, not by outcome or score.
    Only a previous accepted front measurement can admit a detail.
    """
    cfg=trial(n)
    path=BASE/cfg["id"]
    ep=path/"srdrone"
    root=ep/"private/robot"
    seals=read(ep/"digests.json")
    def verify(file):
        if digest(file)!=seals[str(file.relative_to(ep))]:
            raise ValueError("Historical evidence changed")
    if (digest(path/"registration.json")!=read(ep/"start.json")["registration"]
            or read(path/"registration.json")["config"]!=cfg or not cfg["execution_scope"]["combine"]):
        raise ValueError("Unapproved material")
    verify(ep/"start.json")
    verify(root/"model_calls.jsonl")
    verify(root/"scheduler.jsonl")
    sensor=controls(cfg)["inspection"]
    sites=tuple("S%d"%i for i in range(1,5))
    observations={}
    times={}
    out={}
    logged={v["call"]:v for v in lines(root/"scheduler.jsonl") if v["event"]=="receipt"}
    for i,c in enumerate(lines(root/"model_calls.jsonl"),1):
        data=c["input"]
        if (c["model"]!="gpt-6.1-terra" or c["reasoning_effort"]!="medium"
                or data.get("authorized_task",data.get("task"))!=cfg["instruction"]):
            raise ValueError("Different task")
        ids=shown_ids(data)
        sent=c["dispatched_monotonic_seconds"]
        if len(ids)!=len(c["image_sha256"]):
            raise ValueError("Mismatched upload")
        probes=data.get("question_photos",[])
        for q in probes:
            key=q["view"]
            if key in out or key[0]!=section:
                continue
            written=c.get("connection_phase_seconds",{}).get("submitted")
            if (type(written) not in (float,int) or c.get("error")
                    or not 0<=written<=c["return_monotonic_seconds"]-sent):
                raise ValueError("No evidence of a submitted and returned historical read")
            image=q["image_id"]
            if (ids.count(image)!=1 or q["object_id"]!=key or q["field"]!=sensor.name(key)
                    or "S"+key[1:] not in sites):
                raise ValueError("Inconsistent question")
            j=ids.index(image)
            file=root/(image+".jpg")
            verify(file)
            verify(file.with_suffix(".json"))
            frame=read(file.with_suffix(".json"))
            if (frame["key"]!=key or frame["image_id"]!=image or frame["received"]>sent or
                    frame["sha256"]!=c["image_sha256"][j] or digest(file)!=frame["sha256"]):
                raise ValueError("Invalid physical source")
            if key.startswith("D"):
                s="S"+key[1:]
                gate=max(times.values()) if sensor.collective and times else times.get(s,float("inf"))
                if (s not in sensor.released(sites,observations) or gate>=sent or
                        not getattr(sensor,"precollect",False) and gate>frame["camera_begin"]):
                    raise ValueError("No preceding authorization")
            out[key]=dict(question=q,file=str(file),digest=frame["sha256"],index=i)
        if len(out)==(4 if section=="S" else 2):
            return list(out.values())
        if section!="D":
            continue
        event=logged.get(i,{})
        if event.get("violations") or event.get("conflict"):
            raise ValueError("Uncertain permission")
        result=c.get("output") or {}
        for k in set(event.get("accepted",()))&set(sites):
            values=[]
            for row in result.get("records",[]) or []:
                if row.get("object_id")!=k or row.get("evidence_image_id") not in ids:
                    continue
                pic=row["evidence_image_id"]
                f=root/(pic+".json")
                verify(f)
                verify(f.with_suffix(".jpg"))
                meta=read(f)
                if (meta["key"]!=k or meta["received"]>sent or meta["sha256"]!=c["image_sha256"][ids.index(pic)]
                        or digest(f.with_suffix(".jpg"))!=meta["sha256"]):
                    raise ValueError("Unverified release source")
                values.extend(v for site,v in sensor.fields(row,sites) if site==k)
            if (not values or len(set(values))!=1 or k in observations and observations[k]!=values[0]
                    or event["t"]<c["return_monotonic_seconds"]):
                raise ValueError("Invalid primary observation")
            observations[k]=values[0]
            times[k]=event["t"]
    raise ValueError("Incomplete historical sensor panel")


def panels():
    index=0
    for phase,examples in PHASES:
        for n,side in examples:
            sources=available(n,side)
            orders=[[[v] for v in sources],[sources]]
            if index%2==0:
                orders.reverse()
            for jobs in orders:
                for items in jobs:
                    prompt,data=packet(controls(trial(n))["inspection"],[s["question"] for s in items])
                    yield dict(block=n,section=side,phase=phase,width=len(items),
                               items=items,prompt=prompt,input=data)
            index+=1


def planned(balance):
    counts=[]
    remaining=balance
    for phase,examples in PHASES:
        needed=sum(5 if k=="S" else 3 for n,k in examples)
        if needed>remaining:
            break
        counts.append(phase)
        remaining-=needed
    return counts


def register():
    rows=list(positions())
    before=admission(rows)
    if (before["admitted"] or before["upcoming"] and before["upcoming"][2]=="active"
            or before["sealed"]<128+4*3 or before["available"]>=56):
        raise ValueError("Complete the full comparison before using residual balance")
    use=planned(before["available"])
    if not use:
        raise ValueError("No complete paired diagnostic fits")
    return dict(version=VERSION,model="gpt-6.1-terra",effort="medium",before=before["used"],
                groups=before["sealed"],cap=LIMIT,stages=use,
                files={str(p):digest(p) for p in DEPENDENCIES},checks=digest_json(rows),
                jobs=[j for j in panels() if j["phase"] in use])


def audit(reg):
    if reg!=register() or reg["before"]+len(reg["jobs"])>LIMIT:
        raise ValueError("Protocol or campaign drift")
    reached=[]
    for i,job in enumerate(reg["jobs"]):
        ep=ROOT/("q%02d"%i)
        if not ep.exists():
            continue
        if len(reached)!=i or not (ep/"sealed.json").exists():
            raise ValueError("Unsettled request. Never retry automatically.")
        meta=read(ep/"sealed.json")
        files=meta["files"]
        start=read(ep/"start.json")
        if (any(digest(ep/k)!=d for k,d in files.items()) or start["job"]!=digest_json(job)
                or start["registered"]!=digest(ROOT/"registration.json")):
            raise ValueError("Altered attempt")
        if len(lines(ep/"sends.jsonl"))!=meta["n"]:
            raise ValueError("Broken reservation")
        reached.append(meta)
    return reached


def submit(reg):
    from scripts.flexed_v8_online import client
    # Exact input validation before issuing, no trial arm sees a grade.
    done=audit(reg)
    if any(not r["complete"] for r in done):
        raise ValueError("Stopped at an incomplete attempt")
    for i in range(len(done),len(reg["jobs"])):
        job=reg["jobs"][i]
        if reg["before"]+i>=LIMIT:
            raise ValueError("Cumulative cap")
        ep=ROOT/("q%02d"%i)
        photos=[]
        for s in job["items"]:
            blob=Path(s["file"]).read_bytes()
            if sha256(blob).hexdigest()!=s["digest"]:
                raise ValueError("Replaced image")
            photos.append(observation_attachment(s["question"]["image_id"],blob,current=False))
        model=client(ep,dict(per_request=BOUND,per_arm=1))
        ep.mkdir()
        write(ep/"start.json",dict(job=digest_json(job),registered=digest(ROOT/"registration.json")))
        print("dispatch",i,job["phase"],job["block"],job["width"],flush=True)
        try:
            model.request(job["prompt"],job["input"],photos,attempt_limit=1)
        finally:
            sends=lines(ep/"sends.jsonl")
            calls=lines(ep/"model_calls.jsonl")
            complete=(len(sends)==len(calls)==1 and not calls[0].get("error")
                    and calls[0]["input"]==job["input"] and sends[0]["limit"]==1
                    and calls[0]["model"]==reg["model"] and calls[0]["reasoning_effort"]==reg["effort"]
                    and calls[0]["image_sha256"]==sends[0]["image_sha256"]==[s["digest"] for s in job["items"]]
                    and sha256(job["prompt"].encode()).hexdigest()==calls[0]["instructions_sha256"])
            write(ep/"sealed.json",dict(n=len(sends),complete=complete,
                  files={p.name:digest(p) for p in ep.iterdir() if p.is_file()}))
        if not complete:
            raise ValueError("Unexpected reply envelope")
    print("closed",len(reg["jobs"]),reg["before"]+len(reg["jobs"]),flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("probe","register","run","audit"))
    opt=parser.parse_args()
    if opt.mode=="probe":
        data=list(panels())
        print("only material check",len(data),len(set(s["file"] for j in data for s in j["items"])))
    else:
        with (BASE/"service.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if opt.mode=="register":
                draft=register()
                ROOT.mkdir(exist_ok=False)
                write(ROOT/"registration.json",draft)
                print(draft["stages"],draft["before"],len(draft["jobs"]))
            else:
                saved=read(ROOT/"registration.json")
                if opt.mode=="audit":
                    status=audit(saved)
                    print("closed",len(status),"new attempts",sum(r["n"] for r in status))
                else:
                    submit(saved)
