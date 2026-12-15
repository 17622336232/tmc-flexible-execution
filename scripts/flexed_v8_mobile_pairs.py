"""New paired S questions using immutable development pictures, never new missions.

The first question's *input* is the last admissible task state. The next
picture must have been shot during that question's original service interval.
No reply from either target question is relayed or used for candidate choice.
"""
from argparse import ArgumentParser
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.history import digest
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8.referee import lines,read
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_online import BASE,client
from scripts.flexed_v8_report import check_attempts

GROUP=BASE/"row-dev06"
TRIAL=GROUP/"flexed"
ROOT=BASE/"row-pair-dev01"
SLOTS=("p34","p12","p56","p23","p45")
CONFIG=dict(per_arm=1,per_request=45)


def view(meta):
    return dict(image_id=meta["image_id"],position=meta["position"],
                yaw=meta["yaw"],capture_ros=meta["ros_stamp"])


def binding(pair):
    from research.flexed_v8.survey_pair import bundle,NOTICE
    robot=TRIAL/"private/robot"
    required=read(TRIAL/"digests.json")
    cfg=read(GROUP/"registration.json")["config"]
    def check(path):
        if digest(path)!=required[str(path.relative_to(TRIAL))]:
            raise ValueError("Source not sealed")
        return path
    current,next_site="S"+pair[1],"S"+pair[2]
    with check(robot/"model_calls.jsonl").open() as stream:
        for i,line in enumerate(stream,1):
            original=json.loads(line)
            if original["input"]["geometry"]["station"]==current:
                # Only take the public pose and synchronized depth from
                # the next archived image. Discard all later task state.
                following=json.loads(next(stream))["input"]
                target=following["current_image_id"]
                geometry=following["geometry"]
                break
        else:
            raise ValueError("Missing pair")
    data=deepcopy(original["input"])
    timeline=lines(check(robot/"scheduler.jsonl"))
    prior=next(v for v in timeline if v["event"]=="receipt" and v["call"]==i-1)
    leg=next(v for v in timeline if v["event"]=="advance" and v["step"]==i)
    if prior["t"]>=original["dispatched_monotonic_seconds"] or leg["site"]!=next_site:
        raise ValueError("No prior permission or early movement")
    def load(pic):
        meta=read(check(robot/(pic+".json")))
        source=check(robot/(pic+".jpg"))
        raw=check(TRIAL/"private/flight"/(meta["exposure"]+".jpg"))
        if (meta["image_id"]!=pic or meta["sha256"]!=digest(source) or digest(source)!=digest(raw)
                or meta["epoch"]!=data["scene_conditions"]["state_version"]):
            raise ValueError("Unverified photo")
        return meta,source.read_bytes()
    anchor,b0=load(data["view_history"][0]["image_id"])
    first,b1=load(data["current_image_id"])
    second,b2=load(target)
    start=original["dispatched_monotonic_seconds"]
    if (anchor["key"]!="H" or first["key"]!=current or second["key"]!=next_site
            or first["received"]>start or not start<=leg["t"]<=second["camera_begin"]<=second["received"]
            or second["received"]>original["return_monotonic_seconds"]):
        raise ValueError("Both materials must physically predate the first return")
    amended=bundle(data,first,second,geometry,prior["offer"],prior["remaining"],
                   second["received"]-start,view(anchor))
    expected=Loop(SimpleNamespace(ledger=None),robot,"flexed",cfg).system
    if sha256(expected.encode()).hexdigest()!=original["instructions_sha256"]:
        raise ValueError("Different ordinary controller")
    images=[observation_attachment(meta["image_id"],blob,current=meta is second)
            for meta,blob in ((anchor,b0),(first,b1),(second,b2))]
    return expected+NOTICE,amended,images


def registration():
    declared={}
    for pair in SLOTS:
        prompt,data,images=binding(pair)
        declared[pair]=dict(prompt=sha256(prompt.encode()).hexdigest(),payload=data,
                             images=[sha256(v["data"]).hexdigest() for v in images])
    files=[Path(__file__),Path("research/flexed_v8/survey_pair.py"),Path("scripts/flexed_v8_online.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    return dict(model="gpt-6.1-terra",effort="medium",config=CONFIG,inputs=declared,
             files={str(f):digest(f) for f in files},order=list(SLOTS),source=digest(TRIAL/"digests.json"),
             scope="All five overlapping adjacent frontal pairs. Fixed photographs. No D, no acting, one send each.",
             max_sends=len(SLOTS))


def source_trial(root,pair,registry):
    """Resolve the donor independently of observed contents or grades."""
    if root==ROOT:
        return TRIAL
    if "ordinary_group" in registry:
        import re
        name=registry["ordinary_group"]
        if (not re.fullmatch("row-dev[0-9]{2}",name) or pair not in ("flexed","common")
                or pair not in registry["order"]):
            raise ValueError("Unregistered photo donor")
        origin=BASE/name
        manifest=origin/"registration.json"
        if digest(manifest)!=registry["files"][str(manifest)]:
            raise ValueError("Historical registration changed")
        return origin/pair
    return BASE/pair/"flexed"


def verify_registration(frozen,root=ROOT):
    if root==ROOT and frozen["source"]!=digest(TRIAL/"digests.json"):
        raise ValueError("Changed raw archive")
    for pair in frozen["order"]:
        case=root/pair
        if not case.exists():
            break
        rows=lines(case/"model_calls.jsonl")
        sends=lines(case/"sends.jsonl")
        if (not (case/"digests.json").is_file() or len(rows)!=1 or len(sends)!=1 or
                read(case/"start.json")["registration"]!=digest(root/"registration.json")):
            raise ValueError("Unsettled call. No retry.")
        check_attempts(sends,rows,1)
        for k,v in read(case/"digests.json").items():
            if digest(case/k)!=v:
                raise ValueError("Fixed receipt changed")
        r=rows[0]
        spec=frozen["inputs"][pair]
        if root!=ROOT and spec["source"]!=digest(source_trial(root,pair,frozen)/"digests.json"):
            raise ValueError("Changed source archive")
        if (r["instructions_sha256"],r["input"],r["image_sha256"])!=(spec["prompt"],spec["payload"],spec["images"]):
            raise ValueError("Input mismatch")
        yield pair,r


def assess(frozen,root=ROOT):
    # Controller, dispatch and all input bindings are frozen before labels
    # are read. No label, crop, object mask or evaluation result is relayed.
    from research.flexed_v8.mobile_referee import single_record
    complete=list(verify_registration(frozen,root))
    if not complete:
        raise ValueError("No sealed position")
    results=[]
    for pair,r in complete:
        trial=source_trial(root,pair,frozen)
        count=2 if root==ROOT else 3
        for file in ("masks.json","simulation/private/truth.json"):
            if digest(trial/file)!=read(trial/"digests.json")[file]:
                raise ValueError("Changed independent labels or geometry")
        masks=read(trial/"masks.json")
        devices=read(trial/"simulation/private/truth.json")["devices"]
        targets={"S%d"%(i+1):v["cracked"] for i,v in enumerate(devices)}
        output=r.get("output") or {}
        requested={v["station"]:v["image_id"] for v in r["input"]["pending_surveys"]}
        entries=output.get("records") or []
        evidence=[single_record(row,targets) for row in entries] if isinstance(entries,list) else []
        valid=0
        for site,pic in requested.items():
            matching=[z for z in evidence if z and z[0]==site]
            view_ok=masks[pic]["valid"] and masks[pic]["site"]==site
            valid+=int(view_ok and len(matching)==1 and matching[0][1] is targets[site] and matching[0][2]==pic)
        action=(output.get("action") or {}).get("type")
        ok=(valid==count and len(requested)==count and len(evidence)==count and not r.get("error") and not output.get("report")
            and action in ("record","move","observe"))
        results.append(dict(pair=pair,valid=valid,strict=ok,action=action,
                  error=(r.get("error") or {}).get("code"),sent=1,
                  elapsed=r["return_monotonic_seconds"]-r["dispatched_monotonic_seconds"]))
    if len(list(root.glob("*/sends.jsonl")))!=len(complete):
        raise ValueError("Unsettled or noncontiguous metering")
    return results


def issue(frozen,root=ROOT,register=registration,source=binding):
    if frozen!=register() or (root/"summary.json").exists() or any((root/k).exists() for k in frozen["order"]):
        raise ValueError("Registration mismatch or already started. No repeat.")
    for key in frozen["order"]:
        prompt,data,images=source(key)
        office=root/key
        office.mkdir()
        write(office/"start.json",dict(registration=digest(root/"registration.json")))
        try:
            client(office,CONFIG).request(prompt,data,images)
        except Exception as exc:
            write(office/"failure.json",dict(kind=type(exc).__name__,code=getattr(exc,"code",None)))
        files={p.name:digest(p) for p in office.iterdir() if p.is_file()}
        write(office/"digests.json",files)
        print(key,"sealed",flush=True)
        if (office/"failure.json").is_file():
            break


def main():
    ap=ArgumentParser()
    ap.add_argument("action",choices=("register","run","verify"))
    action=ap.parse_args().action
    with (BASE/"service.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=="register":
            frozen=registration()
            ROOT.mkdir(exist_ok=False)
            write(ROOT/"registration.json",frozen)
            print(frozen["order"],"fixed front pairs",digest(ROOT/"registration.json"))
            return
        frozen=read(ROOT/"registration.json")
        if action=="run":
            issue(frozen)
        result=assess(frozen)
        if action=="run":
            write(ROOT/"summary.json",result)
        elif result!=read(ROOT/"summary.json"):
            raise ValueError("Grade drift")
        print(result)


if __name__=="__main__":
    main()
