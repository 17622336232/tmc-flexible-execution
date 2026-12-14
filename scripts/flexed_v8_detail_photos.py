"""One metered, fixed-image question per already eligible mobile source.

Discover sources from receipt prefixes before looking at target outcomes.
The later physical exposure is an archived input for a new question only.
It never becomes a counterfactual action or part of an earlier grade.
"""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.history import digest
from research.flexed_v8.mobile import Ledger
from research.flexed_v8.mobile_execution import Loop,shown_ids
from research.flexed_v8.detail_pair import bundle,NOTICE
from research.flexed_v8.referee import read,lines
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_pairs import view
from scripts.flexed_v8_online import BASE,client
from scripts.flexed_v8_report import check_attempts

ROOT=BASE/"row-detail-dev01"
CONFIG=dict(per_arm=1,per_request=45)
GROUPS=tuple("row-dev%02d"%i for i in range(4,12))


def binding(group,arm="flexed",*,native_config=False,match_registered_task=False):
    trial=BASE/group/arm
    robot=trial/"private/robot"
    seal=read(trial/"digests.json")
    cfg=read(trial.parent/"registration.json")["config"]
    def checked(path):
        if digest(path)!=seal[str(path.relative_to(trial))]:
            raise ValueError("Archive changed")
        return path
    def load(pic):
        meta=read(checked(robot/(pic+".json")))
        src=checked(robot/(pic+".jpg"))
        frame=checked(trial/"private/flight"/(meta["exposure"]+".jpg"))
        if meta["image_id"]!=pic or meta["sha256"]!=digest(src) or digest(src)!=digest(frame):
            raise ValueError("Photo identity mismatch")
        return meta,src.read_bytes()
    def request_only(line):
        # Target replies and transport result fields are not parsed.
        raw=line.split(', "output":',1)[0].split(', "error":',1)[0]
        return json.loads(raw+"}")["input"]
    ledger=None
    with checked(robot/"model_calls.jsonl").open() as stream:
        for i,line in enumerate(stream,1):
            data=request_only(line)
            place=data["geometry"]["station"]
            if place.startswith("D"):
                break
            q=json.loads(line)
            if q.get("error"):
                return None
            if ledger is None:
                scene=data["scene_conditions"]
                ledger=Ledger(tuple(k for k in scene["service_poses"] if k.startswith("S")),scene["state_version"])
            ids=shown_ids(data)
            if len(ids)!=len(q["image_sha256"]):
                raise ValueError("Unbound prior attachment")
            attached={}
            for key,expected in zip(ids,q["image_sha256"]):
                meta,_=load(key)
                if meta["sha256"]!=expected or meta["received"]>q["dispatched_monotonic_seconds"]:
                    raise ValueError("Prefix evidence changed")
                attached[key]=meta
            ledger.accept(q["output"],attached,q["return_monotonic_seconds"])
        else:
            return None
        missing=[entry.name for entry in ledger.outstanding]
        if (ledger.violations or ledger.conflict or len(missing)!=2 or not all(k.startswith("D") for k in missing)
                or place not in missing or not all(ledger.permits(k) for k in missing)
                or any(k not in ledger.facts for k in ledger.sites)):
            return None
        if data.get("pending_details") or data.get("pending_recheck"):
            return None
        following=request_only(next(stream))
        second_id=following["current_image_id"]
        geometry=following["geometry"]
        if set(missing)!={place,geometry["station"]}:
            return None
    anchor,b0=load(data["view_history"][0]["image_id"])
    first,b1=load(data["current_image_id"])
    second,b2=load(second_id)
    if (anchor["key"]!="H" or len(ledger.sites)!=6 or
            any(r.get("facts",{}).get("asset_id") for r in data["records"])):
        raise ValueError("Unexpected setup")
    flight=lines(checked(trial/"private/flight/flight.jsonl"))
    # Transfer only physical costs between exposures, never the first
    # D answer, its text, service duration, chosen action or result.
    interval=False
    physical=0.
    start=None
    for e in flight:
        if e["event"]=="camera_end" and e["name"]==first["exposure"]:
            interval=True
            continue
        if interval:
            if e["event"] in ("move_start","camera_start"):
                if start is not None:
                    raise ValueError("Overlapping body observations")
                start=e["t"]
            if e["event"] in ("move_end","camera_end"):
                physical+=e["t"]-start
                start=None
                if e.get("name")==second["exposure"]:
                    break
    else:
        raise ValueError("Missing actual second exposure")
    common=read(Path("config/flexed_v8_mobile_11.json"))
    if match_registered_task:
        if (not native_config or cfg["id"]!=group or cfg["study"]!="development"
                or cfg["model"]!="gpt-6.1-terra" or cfg["effort"]!="medium" or cfg["count"]!=6
                or data["authorized_task"]!=cfg["instruction"] or following["authorized_task"]!=cfg["instruction"]
                or read(checked(trial/"start.json"))["registration"]!=digest(trial.parent/"registration.json")):
            raise ValueError("The registered task must be preserved verbatim")
    elif cfg["instruction"]!=common["instruction"]:
        raise ValueError("Task instruction changed")
    prompt=Loop(SimpleNamespace(ledger=None),robot,"flexed",cfg if native_config else common).system+NOTICE
    amended=bundle(data,first,second,geometry,ledger.sites,missing,ledger.released,physical,view(anchor))
    images=[observation_attachment(m["image_id"],b,current=m is second)
            for m,b in ((anchor,b0),(first,b1),(second,b2))]
    return prompt,amended,images,dict(step=i,physical_s=physical,
          separate_releases=[ledger.released["S"+m["key"][1:]]<=m["camera_begin"] for m in (first,second)])


def registration():
    entries={}
    excluded=[]
    for group in GROUPS:
        job=binding(group)
        if not job:
            excluded.append(group)
            continue
        prompt,data,images,details=job
        entries[group]=dict(receipts=digest(BASE/group/"flexed/digests.json"),
                       prompt=sha256(prompt.encode()).hexdigest(),payload=data,metadata=details,
                       images=[sha256(row["data"]).hexdigest() for row in images])
    if not entries or len(entries)>5:
        raise ValueError("Small assay only")
    files=[Path(__file__),Path("config/flexed_v8_mobile_11.json"),Path("scripts/flexed_v8_online.py"),Path("scripts/flexed_v8_mobile_pairs.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    return dict(model="gpt-6.1-terra",effort="medium",config=CONFIG,max_sends=len(entries),
                files={str(p):digest(p) for p in files},inputs=entries,order=list(entries),excluded=excluded,
                scope="Fixed authorized detail photos only. No action execution, mission time or new online trial.")


def metered(frozen,root=ROOT):
    result=[]
    absent=None
    for group in frozen["order"]:
        ep=root/group
        if not ep.exists():
            absent=absent or group
            continue
        if absent or not (ep/"digests.json").is_file():
            raise ValueError("Unclosed or out-of-order dispatch. No retry.")
        if read(ep/"start.json")["registration"]!=digest(root/"registration.json"):
            raise ValueError("Changed registration")
        if read(ep/"digests.json")!={p.name:digest(p) for p in ep.iterdir() if p.is_file() and p.name!="digests.json"}:
            raise ValueError("Changed evidence")
        calls=lines(ep/"model_calls.jsonl")
        check_attempts(lines(ep/"sends.jsonl"),calls,1)
        r,=calls
        ref=frozen["inputs"][group]
        if ((r["instructions_sha256"],r["input"],r["image_sha256"])!=(ref["prompt"],ref["payload"],ref["images"])
                or ref["receipts"]!=digest(BASE/group/ref.get("arm","flexed")/"digests.json")):
            raise ValueError("Input mismatch")
        result.append((group,r))
    if len(result)>frozen["max_sends"] or len(list(root.glob("*/sends.jsonl")))!=len(result):
        raise ValueError("Unsettled reservations")
    return result


def issue(frozen,n):
    if frozen!=registration() or (ROOT/"summary.json").exists():
        raise ValueError("Registration changed or dispatch settled")
    previous=metered(frozen)
    if any(r.get("error") for _,r in previous):
        raise RuntimeError("Earlier service failure. No further dispatch.")
    for group in frozen["order"][len(previous):len(previous)+n]:
        prompt,data,images,_=binding(group)
        root=ROOT/group
        root.mkdir(exist_ok=False)
        write(root/"start.json",dict(registration=digest(ROOT/"registration.json")))
        try:
            client(root,CONFIG).request(prompt,data,images)
        except Exception as exc:
            write(root/"failure.json",dict(kind=type(exc).__name__,code=getattr(exc,"code",None)))
        write(root/"digests.json",{p.name:digest(p) for p in root.iterdir() if p.is_file()})
        print(group,"settled",flush=True)
        if (root/"failure.json").exists():
            break


def assess(frozen,root=ROOT):
    # Independent grading only after metering. This data never goes into a request.
    from research.flexed_v8.mobile_referee import single_record
    from scripts.flexed_v8_mobile_analysis import clock_data,overlap_at
    results=[]
    for group,r in metered(frozen,root):
        ep=BASE/group/frozen["inputs"][group].get("arm","flexed")
        seal=read(ep/"digests.json")
        for rel in ("masks.json","simulation/private/truth.json","private/robot/model_calls.jsonl","private/flight/flight.jsonl"):
            if digest(ep/rel)!=seal[rel]:
                raise ValueError("Grade input changed")
        masks=read(ep/"masks.json")
        devices=read(ep/"simulation/private/truth.json")["devices"]
        labels={"D%d"%(i+1):d["identity"] for i,d in enumerate(devices) if d["cracked"]}
        output=r.get("output") or {}
        rows=output.get("records",[])
        facts=[single_record(z,["S%d"%(i+1) for i in range(len(devices))]) for z in rows] if isinstance(rows,list) else []
        wanted={q["station"]:q["image_id"] for q in r["input"]["pending_details"]}
        valid=sum(bool(site in labels and masks[pic]["valid"] and masks[pic]["site"]==site and
                   facts.count((site,labels[site],pic))==1) for site,pic in wanted.items())
        action=output.get("action") or {}
        ok=bool(valid==2 and len(facts)==2 and not r.get("error") and action.get("type") in ("record","move","observe")
                and not (output.get("report") or {}).get("records"))
        dt=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]
        jobs,body,_=clock_data(ep)
        idx=frozen["inputs"][group]["metadata"]["step"]
        selected=[j for j in jobs if j[3] in (idx,idx+1)]
        if len(selected)!=2:
            raise ValueError("Expected two actual detail requests")
        overlap=overlap_at(selected,body,"flexed")
        gross=sum(j[1]-j[0] for j in selected)
        results.append(dict(group=group,sent=1,valid=valid,strict=ok,
            action=action.get("type"),error=(r.get("error") or {}).get("code"),elapsed=dt,
            original_two_s=gross,original_overlap_s=overlap,original_blocked_s=gross-overlap,
            conditional_saving_s=gross-overlap-dt if ok else None))
    return results


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("operation",choices=("register","run","verify"))
    ap.add_argument("--count",type=int,choices=range(1,6),default=1)
    opt=ap.parse_args()
    with (BASE/"service.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if opt.operation=="register":
            frozen=registration()
            ROOT.mkdir(exist_ok=False)
            write(ROOT/"registration.json",frozen)
            print(frozen["order"],frozen["excluded"],digest(ROOT/"registration.json"))
        else:
            frozen=read(ROOT/"registration.json")
            if opt.operation=="run":
                issue(frozen,opt.count)
            result=assess(frozen)
            if opt.operation=="run" and len(result)==frozen["max_sends"]:
                write(ROOT/"summary.json",result)
            if (ROOT/"summary.json").exists() and result!=read(ROOT/"summary.json"):
                raise ValueError("Fixed judgment grade changed")
            for r in result:
                print(r["group"],r["strict"],r["valid"],r["action"],r["error"],
                      round(r["elapsed"],3),round(r["original_blocked_s"],3))
