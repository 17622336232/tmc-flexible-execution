"""One new, fixed three-front question per recent autonomous layout.

Use only existing H and S material. The first unasked frame's original
observation defines task history. The two later exposures supply their
camera metadata and RGB, never the original answers or intended actions.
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
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8.referee import read,lines
from research.flexed_v8.survey_pair import bundle_block,MANY_NOTICE
from scripts import flexed_v8_mobile_pairs as fixed
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_online import BASE

ROOT=BASE/"row-triple-dev01"
GROUPS=tuple("row-dev%02d"%k for k in range(10,15))


def posed(group):
    return materials(group,GROUPS)


def materials(group,cohort,*,arm="flexed",count=6,offsets=(0,1,3)):
    """Use the named development source, keeping the original registration fixed."""
    if group not in cohort or arm not in ("flexed","common") or count not in (4,6):
        raise ValueError("Development layout outside registration")
    ep=BASE/group/arm
    seals=read(ep/"digests.json")
    cfg=read(ep.parent/"registration.json")["config"]
    def check(p):
        if digest(p)!=seals[str(p.relative_to(ep))]:
            raise ValueError("Changed camera archive")
        return p
    if (cfg["count"]!=count or arm not in cfg["order"] or cfg["id"]!=group or cfg["study"]!="development"
            or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium"
            or read(check(ep/"start.json"))["registration"]!=digest(ep.parent/"registration.json")):
        raise ValueError("Need ordinary matched equipment")
    robot=ep/"private/robot"
    raw=check(robot/"model_calls.jsonl").read_text().splitlines()
    questions=[json.loads(q.split(', "output":',1)[0].split(', "error":',1)[0]+"}") for q in raw]
    journal=lines(check(robot/"scheduler.jsonl"))
    receipts={v["call"]:v for v in journal if v["event"]=="receipt"}
    work={v["call"]:v for v in journal if v["event"]=="work-update"}
    order=work[1]["scope"]
    variants={}
    if len(order)!=count or set(order)!={"S"+str(k) for k in range(1,count+1)}:
        return {}
    for offset in offsets:
        index=1+offset
        if index+3>len(questions) or index not in receipts or not work.get(index,{}).get("on_owed"):
            continue
        before=receipts[index]
        window=questions[index:index+3]
        data=[q["input"] for q in window]
        keys=order[offset:offset+3]
        if (before.get("conflict") or before.get("violations") or before["offer"]!=order
                or before["t"]>window[0]["dispatched_monotonic_seconds"]
                or not set(keys)<=set(before["remaining"])
                or [v["geometry"]["station"] for v in data]!=keys
                or any(v.get("pending_surveys") or v.get("pending_recheck") or v.get("pending_details") for v in data)):
            continue
        def load(pic):
            meta=read(check(robot/(pic+".json")))
            image=check(robot/(pic+".jpg"))
            frame=check(ep/"private/flight"/(meta["exposure"]+".jpg"))
            source=read(check(ep/"private/flight"/(meta["exposure"]+".json")))
            if (meta["image_id"]!=pic or digest(image)!=digest(frame) or digest(frame)!=meta["sha256"]
                    or meta["epoch"]!=data[0]["scene_conditions"]["state_version"]
                    or any(meta[k]!=source[k] for k in ("received","camera_begin","ros_stamp","epoch","key","sha256"))):
                raise ValueError("Inconsistent sensor source")
            return meta,image.read_bytes()
        initial=data[0]
        origin,b0=load(initial["view_history"][0]["image_id"])
        items=[load(v["current_image_id"]) for v in data]
        photos=[v[0] for v in items]
        if (origin["key"]!="H" or [v["key"] for v in photos]!=keys
                or initial["view_history"][0]!=fixed.view(origin)
                or any(q["image_sha256"][-1]!=m["sha256"] or m["received"]>q["dispatched_monotonic_seconds"]
                       for q,m in zip(window,photos))):
            raise ValueError("Unissued historical images")
        physical=0.
        begun=None
        recording=False
        route=[]
        for item in lines(check(ep/"private/flight/flight.jsonl")):
            if item["event"]=="camera_end" and item["name"]==photos[0]["exposure"]:
                recording=True
                continue
            if recording and item["event"] in ("move_start","camera_start"):
                if begun is not None:
                    raise ValueError("Overlapping flight actions")
                begun=item["t"]
            if recording and item["event"] in ("move_end","camera_end"):
                physical+=item["t"]-begun
                begun=None
                route.append((item["event"],item["key"]))
                if item.get("name")==photos[-1]["exposure"]:
                    break
        if route!=[(action,key) for key in keys[1:] for action in ("move_end","camera_end")]:
            continue
        # Never expose the later frames' original state or those answers.
        amended=bundle_block(initial,photos,data[-1]["geometry"],order,before["remaining"],
                             physical,fixed.view(origin))
        if (any(k in amended for k in ("pending_details","pending_recheck"))
                or any(amended[k]!=initial[k] for k in ("memory","authorized_task","scene_conditions",
                       "records","recent_actions")) or amended["current_image_id"]!=photos[-1]["image_id"]):
            raise ValueError("Unexpected later information")
        originals=[(origin,b0)]+items
        shown=[observation_attachment(m["image_id"],b,current=m is photos[-1]) for m,b in originals]
        cfg=dict(cfg,policy=dict(cfg["policy"],flexible_width=True))
        prompt=Loop(SimpleNamespace(ledger=None),robot,arm,cfg).system+MANY_NOTICE
        variants[offset]=(prompt,amended,shown)
    return variants


def choose():
    seen=Counter()
    selected={}
    # Balance locations, break ties by original survey order.
    for key in GROUPS:
        options=posed(key)
        if options:
            offset=min(options,key=lambda i:(seen[i],i))
            selected[key]=options[offset]
            seen[offset]+=1
    return selected


def register():
    data=choose()
    if not 1<=len(data)<=5:
        raise ValueError("Small calibration only")
    inputs={}
    for g,(prompt,payload,images) in data.items():
        inputs[g]=dict(source=digest(BASE/g/"flexed"/"digests.json"),
                       prompt=sha256(prompt.encode()).hexdigest(),payload=payload,
                       images=[sha256(v["data"]).hexdigest() for v in images])
    files=[Path(__file__),Path(fixed.__file__),Path("scripts/flexed_v8_online.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    return dict(order=list(inputs),excluded=[g for g in GROUPS if g not in inputs],
                inputs=inputs,max_sends=len(inputs),model="gpt-6.1-terra",effort="medium",
                config=fixed.CONFIG,files={str(p):digest(p) for p in files},
                scope="One unasked three-front question per available development layout. "
                      "One H anchor and three independent front images only. No ID reading. "
                      "Score exact scope, values and sources independently after dispatch. "
                      "Every failure is retained. No claim of mission completion or online speed.")


def compare(spec,graded):
    result=[]
    for row in graded:
        k=row["pair"]
        requested=spec["inputs"][k]["payload"]["pending_surveys"]
        sites=[q["station"] for q in requested]
        calls=lines(BASE/k/"flexed/private/robot/model_calls.jsonl")
        ids=[q["image_id"] for q in requested]
        old=[v for v in calls if v["input"]["current_image_id"] in ids]
        times=[q["return_monotonic_seconds"]-q["dispatched_monotonic_seconds"] for q in old]
        clean=len(old)==3 and all("output" in q and not q.get("error") for q in old)
        result.append(dict(row,sites=sites,original_service_s=sum(times) if clean else None))
    return result


def extend(prior,out):
    """Only calibrated prices and anonymous action histories reach the policy."""
    from scripts.flexed_v8_mobile_analysis import clock_data
    h=read(prior)
    if out.exists() or "last_front_overlap" in h:
        raise ValueError("Use a fresh output and non-augmented predecessor")
    spec=read(ROOT/"registration.json")
    grades=read(ROOT/"summary.json")
    attempts=list(fixed.verify_registration(spec,ROOT))
    if (len(grades)!=spec["max_sends"] or len(attempts)!=len(grades) or
            any(v["pair"]!=k or v["elapsed"]!=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
                or v["error"]!=(r.get("error") or {}).get("code") for v,(k,r) in zip(grades,attempts))):
        raise ValueError("Unfinished or mixed calibration")
    triples=h.setdefault("triple_surveys",[])
    if any(v.get("source_kind")!="returned-packet" for v in triples):
        raise ValueError("Repeated calibration")
    for i,v in enumerate(grades):
        triples.append(dict(case=len(triples),source_kind="fixed-triple",
                            duration=v["elapsed"],sources=["fixed-%d"%k for k in range(3*i,3*i+3)],
                            ok=v["strict"] and v["valid"]==3))
    for file in [prior,ROOT/"registration.json",ROOT/"summary.json"]+[ROOT/k/"digests.json" for k,_ in attempts]:
        h["sources"][str(file)]=digest(file)
    historical=[]
    # Include the actual terminal overlap paid on all ordinary asynchronous
    # paths. A competing schedule must beat this credit as well. Do not
    # invent a release for a timed-out request.
    for block in sorted({r["block"] for r in h["mobile"]}):
        group,arm=block.split("/")
        if arm in ("original","common"):
            continue
        ep=BASE/group/arm
        cfg=read(ep.parent/"registration.json")["config"]
        if cfg["count"]<4:
            continue
        seal=read(ep/"digests.json")
        for name in ("private/robot/model_calls.jsonl","private/flight/flight.jsonl"):
            path=ep/name
            if digest(path)!=seal[name] or h["sources"].get(str(path))!=seal[name]:
                raise ValueError("Missing preceding timestamps")
        jobs,body,_=clock_data(ep)
        calls=lines(ep/"private/robot/model_calls.jsonl")
        for i,row in enumerate(calls):
            data=row["input"]
            if data["geometry"]["station"]!="S"+str(cfg["count"]):
                continue
            if (data.get("pending_surveys") or data.get("pending_recheck") or row.get("error")
                    or row["logical_job_attempt"]!=i+1):
                break
            t,z=jobs[i][:2]
            credit=sum(max(0.,min(end,z)-max(start,t)) for start,end,_,site in body
                       if site.startswith(("D","via-")))
            historical.append(dict(group=group,count=cfg["count"],overlap_s=credit,duration=z-t))
            break
    h["last_front_overlap"]=historical
    h["scope"]+=" Separate fixed and real three-front clock support. Credit prior asynchronous terminal actions."
    write(out,h)
    print("Three-front rows",len(triples),"terminal clocks",len(historical))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("action",choices=("register","run","verify","extend"))
    p.add_argument("--prior",type=Path)
    p.add_argument("--out",type=Path)
    arg=p.parse_args()
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f=ROOT/"registration.json"
        if arg.action=="extend":
            if not arg.prior or not arg.out:
                p.error("Need a predecessor and new history path")
            extend(arg.prior,arg.out)
            raise SystemExit(0)
        if arg.action=="register":
            spec=register()
            ROOT.mkdir(exist_ok=False)
            write(f,spec)
            print(spec["order"],spec["excluded"],spec["max_sends"],digest(f))
        else:
            spec=read(f)
            if arg.action=="run":
                items=choose()
                fixed.issue(spec,root=ROOT,register=register,source=items.__getitem__)
            scores=fixed.assess(spec,ROOT)
            result=compare(spec,scores)
            if arg.action=="run":
                write(ROOT/"summary.json",result)
            elif result!=read(ROOT/"summary.json"):
                raise ValueError("Calibration changed")
            for v in result:
                print(v["pair"],v["sites"],v["strict"],v["valid"],round(v["elapsed"],3),v["error"])
