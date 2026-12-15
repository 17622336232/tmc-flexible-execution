"""One offline material set per prior four-site layout. Real calls, no flight.

Before reading any labels, commit the input, prompt, independent camera
sources, trajectory cut and fixed budget. Never issue another observation
for a position where a request has already been attempted.
"""
from argparse import ArgumentParser
from copy import deepcopy
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from experiments.task_attack.model import observation_attachment
from research.flexed_v8.attachments import shown_ids
from research.flexed_v8.history import digest
from research.flexed_v8.inspection import Inspection
from research.flexed_v8.mobile_execution import Loop
from research.flexed_v8.referee import read,lines
from research.flexed_v8.survey_pair import bundle_block,MANY_NOTICE
from scripts.flexed_v8_diagnostics import write
from scripts.flexed_v8_mobile_analysis import BASE,clock_data
from scripts.flexed_v8_mobile_pairs import issue,CONFIG
from scripts.flexed_v8_report import check_attempts

ROOT=BASE/"cross-reading-01"
GROUPS=("row-dev22","row-cross01","row-cross02","row-cross03")
SITES=("S1","S2","S3","S4")


def spec(folder):
    return read(folder/"registration.json")["config"]


def material(group):
    if group not in GROUPS:
        raise ValueError("Not in the previous matched four-site cohort")
    origin=BASE/group
    f=origin/"flexed"
    cfg=spec(origin)
    seals=read(f/"digests.json")
    def local(path):
        p=f/path
        if digest(p)!=seals[path]:
            raise ValueError("Changed source")
        return p
    if (cfg["study"]!="development" or cfg["count"]!=4 or cfg["model"]!="gpt-6.1-terra"
            or cfg["effort"]!="medium" or "calibration_cracks" in cfg):
        raise ValueError("Only a sealed ordinary layout")
    # All four views are always required and unconstrained in these contracts.
    # No subsequent judgment or memory can be copied. Only the S4 sensor
    # geometry and the physical durations of the intervening work are added.
    records=lines(local("private/robot/model_calls.jsonl"))
    data=deepcopy(records[1]["input"])
    if (records[0]["output"].get("work",{}).get("sweep")!=list(SITES) or data["records"]
            or cfg["instruction"]!=data["authorized_task"] or len(data["view_history"])!=2
            or data["geometry"]["station"]!="S1"):
        raise ValueError("No matching work offer and initial ordinary question")
    meta=[]
    images=[]
    for site in SITES:
        name="onboard_%04d"%(int(site[1:])+1)
        row=read(local("private/robot/"+name+".json"))
        jpg=local("private/robot/"+name+".jpg")
        raw=row["exposure"]
        if not raw.startswith("onboard_") or not raw[8:].isdigit():
            raise ValueError("Unknown exposure")
        if (row["key"]!=site or row["image_id"]!=name or digest(jpg)!=row["sha256"]
                or row["sha256"]!=digest(local("private/flight/"+raw+".jpg"))
                or row["received"]!=read(local("private/flight/"+raw+".json"))["received"]):
            raise ValueError("Unbound actual survey")
        meta.append(row)
        images.append(observation_attachment(name,jpg.read_bytes(),current=site==SITES[-1]))
    last=records[4]["input"]["geometry"]
    if set(last)!={"position","yaw","camera","measured_surface_grid","station"}:
        raise ValueError("Unreviewed geometry field")
    local("private/flight/flight.jsonl")
    _,body,open_action=clock_data(f)
    legs=[v for v in body if meta[0]["received"]<v[0]<=meta[-1]["received"]]
    if open_action or [v[2:] for v in legs]!=[(k,s) for s in SITES[1:] for k in ("move","photo")]:
        raise ValueError("Not a contiguous unconditioned survey")
    elapsed=sum(b-a for a,b,_,_ in legs)
    packet=bundle_block(data,meta,last,SITES,SITES,elapsed,data["view_history"][0],full_width=True)
    if shown_ids(packet)!=[m["image_id"] for m in meta] or len({v["sha256"] for v in meta})!=4:
        raise ValueError("Incorrect attachment set")
    schema=Inspection.load(dict(cfg["transfer"],max_surveys=4)) if cfg.get("transfer") else None
    robot=SimpleNamespace(inspection=schema,ledger=None)
    loop=Loop(robot,None,"flexed",dict(policy=cfg["policy"]))
    prompt=loop.system+MANY_NOTICE
    if schema:
        prompt,packet=schema.adapt_request(prompt,packet,True)
    else:
        prompt=prompt.replace("一、二或三个正面","一至四个正面").replace("一至三个必查正面","一至四个必查正面")
    if (packet["records"] or packet["memory"]!=data["memory"]
            or any(x["station"]!=s or x["field"]!=("cracked" if not schema else schema.first)
                   for s,x in zip(SITES,packet["pending_surveys"]))):
        raise ValueError("Future information or a conditional question")
    hashes={m["sha256"] for m in meta}
    for p in origin.glob("*/private/robot/model_calls.jsonl"):
        if any(set(r["image_sha256"])==hashes for r in lines(p)):
            raise ValueError("Four photos already read together")
    return prompt,packet,images


def register():
    members={}
    for group in GROUPS:
        prompt,packet,images=material(group)
        members[group]=dict(prompt=sha256(prompt.encode()).hexdigest(),
            payload=packet,images=[sha256(i["data"]).hexdigest() for i in images],
            source=digest(BASE/group/"flexed/digests.json"))
    files=[Path(__file__),Path("scripts/flexed_v8_online.py"),Path("scripts/flexed_v8_mobile_pairs.py"),
           Path("experiments/task_attack/model.py"),Path("bridge/uav_bridge/responses_transport.py")]
    files+=sorted(Path("research/flexed_v8").glob("*.py"))
    return dict(model="gpt-6.1-terra",effort="medium",config=CONFIG,inputs=members,
        order=list(GROUPS),max_sends=len(GROUPS),files={str(p):digest(p) for p in files},
        scope="All prior four-site FlexED layouts. Unconditional images only. No actions, new truth or live task claims.")


def threshold(group):
    # Retrospective sensitivity only. Charge three backup captures and any
    # legal early continuation delayed by waiting for all four images.
    f=BASE/group/"flexed"
    jobs,body,_=clock_data(f)
    start=jobs[1][0]
    stop=jobs[4][1]
    parts=[v for v in body if start<=v[0]<stop]
    survey=sum(b-a for a,b,_,s in parts if s.startswith("S"))
    lost=sum(min(b,stop)-a for a,b,_,s in parts if not s.startswith("S"))
    spare=3*median(b-a for a,b,t,s in body if t=="photo" and s.startswith("S"))
    return dict(group=group,observed_window_s=stop-start,physical_s=survey,early_suffix_s=lost,
                three_spare_proxy_s=spare,service_parity_s=stop-start-survey-lost-spare)


def assess(registry):
    from research.flexed_v8.inspection_referee import expected,item
    from research.flexed_v8.mobile_referee import single_record
    rows=[]
    for group in GROUPS:
        case=ROOT/group
        if not case.exists():
            break
        if read(case/"start.json")["registration"]!=digest(ROOT/"registration.json"):
            raise ValueError("Changed manifest")
        for name,h in read(case/"digests.json").items():
            if digest(case/name)!=h:
                raise ValueError("Changed response")
        calls=lines(case/"model_calls.jsonl")
        sends=lines(case/"sends.jsonl")
        check_attempts(sends,calls,1)
        if len(sends)!=1 or len(calls)!=1:
            raise ValueError("Unsettled reserved request")
        v=calls[0]
        source=registry["inputs"][group]
        if (v["input"]!=source["payload"] or v["instructions_sha256"]!=source["prompt"]
                or v["image_sha256"]!=source["images"]):
            raise ValueError("Dispatch differs from original registration")
        base=BASE/group
        f=base/"flexed"
        if digest(f/"digests.json")!=source["source"]:
            raise ValueError("Changed origin")
        for filename in ("simulation/private/truth.json","masks.json","private/robot/model_calls.jsonl","private/flight/flight.jsonl"):
            if digest(f/filename)!=read(f/"digests.json")[filename]:
                raise ValueError("Changed independent grading input")
        masks=read(f/"masks.json")
        devices=read(f/"simulation/private/truth.json")["devices"]
        cfg=spec(base)
        truth=(expected(cfg,devices) if cfg.get("transfer") else
               {k:d["cracked"] for k,d in zip(SITES,devices)})
        out=v.get("output") or {}
        records=out.get("records") or []
        verified=[]
        parse=(lambda r:item(r,SITES,cfg["transfer"]["family"])) if cfg.get("transfer") else lambda r:single_record(r,SITES)
        for record in records if isinstance(records,list) else []:
            val=parse(record)
            if val and val[0] in SITES:
                site,x,pic=val
                k=SITES.index(site)
                frame=masks.get(pic,{})
                if (pic==source["payload"]["pending_surveys"][k]["image_id"]
                        and frame.get("valid") and frame["site"]==site and frame["sha256"]==source["images"][k]
                        and type(x) is type(truth[site]) and x==truth[site]):
                    verified.append(site)
        act=out.get("action") or {}
        goal=act.get("goal")
        terminal={k for k in truth if k.startswith("D")} if cfg.get("transfer") else {
                    "D"+k[1:] for k in SITES if truth[k]}
        usable=(isinstance(goal,str) and act.get("type")=="move" and goal in (terminal or {"H"}))
        sensors=len(set(verified))
        repeated=(out.get("report") or {}).get("records") or []
        # A return report can repeat the same bound facts. It cannot add a
        # new field, a different source or an unsupported detail.
        exact={parse(r) for r in records} if isinstance(records,list) and all(isinstance(r,dict) for r in records) else set()
        echoed=[parse(r) for r in repeated] if isinstance(repeated,list) else [None]
        consistent=(None not in echoed and len(set(echoed))==len(echoed)
                    and set(echoed)<=exact and (not echoed or not terminal))
        strict=(not v.get("error") and isinstance(records,list) and len(records)==len(verified)==sensors==4
                and consistent)
        # A record-only reply can be valid evidence but cannot be priced as
        # dispatching the next movement without another ordinary turn.
        rows.append(dict(**threshold(group),correct=sensors,valid=strict,next_legal_move=usable,
             duration_s=v["return_monotonic_seconds"]-v["dispatched_monotonic_seconds"],
             error=(v.get("error") or {}).get("code"),phase="fixed-photo calibration"))
    return rows


def support():
    # Export times and interruption flags only. The grader stays outside
    # the online controller, including when restoring an older registration.
    frozen=read(ROOT/"registration.json")
    rows=assess(frozen)
    if rows!=read(ROOT/"summary.json") or len(rows)!=len(GROUPS):
        raise ValueError("Incomplete calibration")
    data=[]
    for row in rows:
        case=ROOT/row["group"]
        output=lines(case/"model_calls.jsonl")[0].get("output") or {}
        action=output.get("action") or {}
        delegated=action.get("type")=="record" and set(action)=={"type"} and not output.get("report")
        data.append(dict(group=row["group"],seconds=row["duration_s"],valid=row["valid"],
                         usable=row["next_legal_move"] or delegated))
    return data


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("mode",choices=("inspect","register","run","verify","export"))
    args=ap.parse_args()
    if args.mode=="inspect":
        for name in GROUPS:
            material(name)
            print(name,threshold(name))
    elif args.mode=="export":
        packet=support()
        write(ROOT/"clock-only.json",packet)
        print(packet)
    elif args.mode=="register":
        registry=register()
        ROOT.mkdir()
        write(ROOT/"registration.json",registry)
        print("Registered",len(registry["inputs"]),"new fixed questions only")
    else:
        with (BASE/"service.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            frozen=read(ROOT/"registration.json")
            if args.mode=="run":
                issue(frozen,ROOT,register,material)
            rows=assess(frozen)
            if args.mode=="run":
                write(ROOT/"summary.json",rows)
            elif rows!=read(ROOT/"summary.json"):
                raise ValueError("Verification mismatch")
            print(json.dumps(rows,indent=2))
