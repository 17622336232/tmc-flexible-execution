"""Metered scalar S1,..,S4 / S123 / S1234 fixed-photo calibration.

No grading, physical devices, fallback service, replacement or retry. A
new attempt needs an exclusive position, previous receipt and the same
registration, bytes and model. Preflight is entirely local.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
from math import isfinite
from pathlib import Path
from experiments.task_attack.model import observation_attachment
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.scalar_read import shape
from scripts import flexed_v8_field_protocol as field
from scripts.flexed_v8_choice_closeout import CLOSED,archived
from scripts.flexed_v8_choice_trial import MODEL,EFFORT,settled,digest,read,lines,write,digest_json
from scripts.flexed_v8_sensor_trial import (DEPENDENCIES,BASE,ROOT as EARLIER,trial,controls,packet)

ID="split-camera-01"
ROOT=BASE/ID
PROTOCOL=Path("docs/FLEXED_V8_SPLIT_PROTOCOL.md")
OLD="97a4415b65c5cdfbaf6b62ab429705c7b7be35159ae07968914061b62c2b3fc7"
PREVIOUS=1028
SENSORS=48
CAP=1244
PLACES=(92,93,94)
ORDER=(82,85,66,78,64,69,55,63)
NAMES=("S1","S2","S3","S4")
# A = four separate services. B = one triple. C = one full service.
# Rotate within each field. No extra S4 service for the split.
CYCLE=("ABC","CBA","BCA","ACB","CAB","BAC","CBA","ABC")
FILES=(*DEPENDENCIES,Path(__file__),PROTOCOL,
    Path("scripts/flexed_v8_choice_closeout.py"),Path("scripts/flexed_v8_choice_trial.py"),
    Path("research/flexed_v8/scalar_read.py"),Path("research/flexed_v8/scalar_history.py"),
    Path("research/flexed_v8/split_survey.py"),Path("research/flexed_v8/release_context.py"),
    Path("research/flexed_v8/paired_choice.py"),Path("research/flexed_v8/paired_execution.py"),
    Path("research/flexed_v8/material_execution.py"))


def previous():
    settled()
    archived()
    if (digest(CLOSED)!=OLD or read(CLOSED)["total"]!=PREVIOUS or
            any((BASE/("row-cross%02d"%i)).exists() for i in range(88,92))):
        raise ValueError("Unsettled historical work")
    if (PREVIOUS+SENSORS+14*4*len(PLACES)!=CAP or CAP>min(1288,field.LIMIT)):
        raise ValueError("Unauthorized campaign size")
    return PREVIOUS


def source(n):
    if n not in ORDER:
        raise ValueError("Not enrolled")
    cfg=field.study(n) if n in field.GROUPS else trial(n)
    sensor=(field.controls if n in field.GROUPS else controls)(cfg)["inspection"]
    location=BASE/cfg["id"]
    ep=location/"srdrone"
    p=ep/"private/robot"
    def verify(name):
        if digest(ep/name)!=seals[name]:
            raise ValueError("Changed material")
    seals=read(ep/"digests.json")
    verify("start.json")
    verify("private/robot/model_calls.jsonl")
    verify("private/robot/scheduler.jsonl")
    if (digest(location/"registration.json")!=read(ep/"start.json")["registration"]
            or read(location/"registration.json")["config"]!=cfg or not cfg["execution_scope"]["combine"]
            or not getattr(sensor,"precollect",False) or sensor.first not in ("blocked","cracked")):
        raise ValueError("Unconfirmed task")
    out={}
    for i,c in enumerate(lines(p/"model_calls.jsonl"),1):
        d=c["input"]
        ids=shown_ids(d)
        if (d.get("authorized_task",d.get("task"))!=cfg["instruction"] or c["model"]!=MODEL
                or c["reasoning_effort"]!=EFFORT or len(ids)!=len(c["image_sha256"])):
            raise ValueError("Different service")
        for q in d.get("question_photos",[]):
            k=q["view"]
            if k not in NAMES or k in out:
                continue
            image=q["image_id"]
            raw=p/(image+".jpg")
            sent=c["dispatched_monotonic_seconds"]
            written=c.get("connection_phase_seconds",{}).get("submitted")
            if (c.get("error") or type(written) not in (int,float)
                    or not 0<=written<=c["return_monotonic_seconds"]-sent
                    or ids.count(image)!=1 or not image or raw.name!=image+".jpg"
                    or q["object_id"]!=k or q["field"]!=sensor.first):
                raise ValueError("Missing historical permission or transmission")
            verify("private/robot/"+image+".jpg")
            verify("private/robot/"+image+".json")
            m=read(raw.with_suffix(".json"))
            if (m["image_id"]!=image or m["key"]!=k or not m["epoch"] or m["received"]>sent
                    or m["sha256"]!=digest(raw) or m["sha256"]!=c["image_sha256"][ids.index(image)]):
                raise ValueError("Unbound exposure")
            out[k]=dict(file=str(raw),digest=m["sha256"],question=q,index=i,epoch=m["epoch"])
        if len(out)==4:
            break
    if tuple(out)!=NAMES or len({x["epoch"] for x in out.values()})!=1:
        raise ValueError("Incomplete or misordered history")
    return cfg,sensor,list(out.values())


def jobs():
    seen=set()
    past={v["digest"] for j in read(EARLIER/"registration.json")["jobs"] for v in j["items"]}
    counts={}
    for n,order in zip(ORDER,CYCLE):
        cfg,s,photos=source(n)
        sig=shape(s,s.first)
        counts[sig]=counts.get(sig,0)+1
        for x in photos:
            if x["digest"] in seen|past:
                raise ValueError("Repeated exposure in calibration")
            seen.add(x["digest"])
        groups=dict(A=[[x] for x in photos],B=[photos[:3]],C=[photos])
        for part in order:
            for items in groups[part]:
                text,data=packet(s,[k["question"] for k in items])
                yield dict(block=n,section="S",part=part,width=len(items),items=items,
                           instrument=sig,prompt=text,input=data)
    if len(seen)!=32 or sorted(counts.values())!=[4,4]:
        raise ValueError("Unplanned instrument or number of blocks")


def plan():
    before=previous()
    layout=list(jobs())
    if len(layout)!=SENSORS or sum(r["width"] for r in layout)!=88:
        raise ValueError("Wrong issue count")
    return dict(version=ID,previous=before,prior_hash=OLD,limit=CAP,model=MODEL,effort=EFFORT,
                timeout=45,one_attempt=True,jobs=layout,files={str(p):digest(p) for p in FILES})


def record(ep,job,registration):
    start=read(ep/"start.json")
    if start!=dict(registration=registration,job=digest_json(job)):
        raise ValueError("Foreign position")
    sends=lines(ep/"sends.jsonl")
    calls=lines(ep/"model_calls.jsonl")
    if len(sends)>1 or len(calls)>1:
        raise ValueError("Multiple attempts")
    images=[s["digest"] for s in job["items"]]
    if sends:
        s,=sends
        if (s["reservation"]!=1 or s["limit"]!=1 or s["model"]!=MODEL
                or s["reasoning_effort"]!=EFFORT or s["image_sha256"]!=images):
            raise ValueError("Unregistered reservation")
    ok=False
    if calls:
        c,=calls
        if (c["logical_job_attempt"]!=1 or c["role"]!="robot" or c["experiment"]!="flexed-v8-simulation"
                or c["model"]!=MODEL or c["reasoning_effort"]!=EFFORT or c["effective_timeout_seconds"]!=45
                or c["instructions_sha256"]!=sha256(job["prompt"].encode()).hexdigest()
                or c["image_sha256"]!=images or c["input"]!=job["input"]):
            raise ValueError("Different question or backend")
        elapsed=c["return_monotonic_seconds"]-c["dispatched_monotonic_seconds"]
        ok=bool(sends) and isfinite(elapsed) and 0.<elapsed<=45. and not c.get("error")
    return dict(attempts=int(bool(sends or calls)),returned=ok,files={p.name:digest(p)
                for p in ep.iterdir() if p.is_file() and p.name!="sealed.json"})


def verify(root=ROOT,*,rebuild=True):
    reg=root/"registration.json"
    q=read(reg)
    if rebuild and q!=plan():
        raise ValueError("Protocol or materials changed")
    if (q["version"]!=ID or q["limit"]!=CAP or q["previous"]!=PREVIOUS
            or len(q["jobs"])!=SENSORS or q["prior_hash"]!=OLD):
        raise ValueError("Unknown scope")
    path=[root/("turn-%02d"%i) for i in range(SENSORS)]
    folders=set(root.glob("turn-*"))
    if folders!=set(path[:len(folders)]):
        raise ValueError("Gap or unexpected job")
    rows=[]
    for ep,job in zip(path[:len(folders)],q["jobs"]):
        if not (ep/"sealed.json").is_file() or rows and not rows[-1]["returned"]:
            raise ValueError("Open or failed job. Never repeat this position")
        v=record(ep,job,digest(reg))
        if read(ep/"sealed.json")!=v:
            raise ValueError("Changed receipt")
        rows.append(v)
    return q,rows,PREVIOUS+sum(x["attempts"] for x in rows)


def run(reg_id):
    from scripts.flexed_v8_online import client
    q,done,spent=verify()
    doc=ROOT/"registration.json"
    if (digest(doc)!=reg_id or any(not v["returned"] for v in done)
            or spent!=PREVIOUS+len(done) or any((BASE/("row-cross%d"%n)).exists() for n in PLACES)):
        raise ValueError("Unconfirmed build, failed service or closed experiment")
    for i in range(len(done),SENSORS):
        if (spent>=min(PREVIOUS+SENSORS,CAP) or digest(doc)!=reg_id or
                any(digest(Path(k))!=v for k,v in q["files"].items())):
            raise ValueError("Budget or version mismatch")
        job=q["jobs"][i]
        images=[]
        for v in job["items"]:
            b=Path(v["file"]).read_bytes()
            if sha256(b).hexdigest()!=v["digest"]:
                raise ValueError("Changed attachment")
            images.append(observation_attachment(v["question"]["image_id"],b,current=False))
        ep=ROOT/("turn-%02d"%i)
        model=client(ep,dict(per_request=45,per_arm=1))
        ep.mkdir(exist_ok=False)
        write(ep/"start.json",dict(registration=reg_id,job=digest_json(job)))
        print("begin",i+1,"of",SENSORS,"group",job["block"],"width",job["width"],flush=True)
        try:
            model.request(job["prompt"],job["input"],images,attempt_limit=1)
        finally:
            sealed=record(ep,job,reg_id)
            write(ep/"sealed.json",sealed)
            spent+=sealed["attempts"]
            print("closed",i+1,"returned",sealed["returned"],"cumulative",spent,flush=True)
        if not sealed["returned"]:
            raise ValueError("Service interrupted. No replacement")
    return verify()[2]


def main():
    a=ArgumentParser()
    a.add_argument("mode",choices=("preview","register","run","audit"))
    a.add_argument("--registration")
    args=a.parse_args()
    if args.mode=="preview":
        q=plan()
        print("previous",q["previous"],"planned",len(q["jobs"]),"digest",digest_json(q))
        return
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=="register":
            q=plan()
            ROOT.mkdir(exist_ok=False)
            write(ROOT/"registration.json",q)
            print(digest(ROOT/"registration.json"))
        elif args.mode=="run":
            print("spent",run(args.registration))
        else:
            q,rows,total=verify()
            print(len(rows),sum(r["returned"] for r in rows),total,digest(ROOT/"registration.json"))


if __name__=="__main__":
    main()
